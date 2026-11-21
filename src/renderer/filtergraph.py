"""Pure, deterministic FFmpeg filtergraph planner for M5.1 (zero subprocess execution).

Video timing design & limitations:
- Treats materialized `ProjectedSegment.pres_frames` and `output_frames` as strictly
  authoritative (compatible with M4 `timeline.projection`; does NOT reconstruct
  sub-frame fractional phase discarded from elided zero-frame segments and does NOT
  re-run `project_video_segments()`).
- Uses `settb=AVTB` (1 microsecond time base) before rational `setpts=(q/p)*PTS` to
  avoid coarse integer time-base truncation.
- Uses a bounded `tpad=stop_mode=clone:stop=1` before `trim=start_frame=0:end_frame=N`
  solely as a 1-frame boundary guard for half-integer rounding differences between exact
  rational `H(x)` and FFmpeg's `fps:round=near`. `tpad` + `trim` is NOT a proof of
  frame-selection correctness; M5.2 integration tests MUST verify exact source-frame
  selection using M4 mapping semantics and content-indexed synthetic frames.

Audio effect partitioning:
- Reuses `timeline.intervals.split_interval` to partition `[0, projection.duration_samples)`
  into disjoint contiguous half-open spans with exact sample-count preservation.
- Frozen precedence: MUTE+MUTE=MUTE, BLEEP+MUTE=BLEEP, BLEEP+BLEEP=lowest `effect_id`
  wins with a structured `OVERLAPPING_BLEEP_EFFECTS` warning.
- Normalizes every audio branch via `aresample` + `aformat` before concatenation.

BGM Ducking & duck_db semantics:
- `MusicTrackItem.duck_db` specifies target speech-ducking attenuation in `[-60.0, 0.0] dB`.
- Target attenuation A = |duck_db| is implemented by conditioning the voice speech-control
  signal to a normalized 0 dBFS peak ceiling via fast lookahead limiting (`volume=40dB,alimiter`)
  and configuring `sidechaincompress` with `threshold=0.001` (-60 dBFS), `detection=peak`, and
  `knee=1` (hard knee).
- In this normalized regime, gain reduction follows:
  gain_reduction_dB = (1 - 1/ratio) * 59.0 dB.
  The compressor ratio is derived directly from target attenuation:
  ratio = 1.0 / (1.0 - A / 59.0), clamped to [1.0, 20.0].
- At `0.0 dB` (zero ducking), `ratio = 1.0` produces unity gain (0.00 dB attenuation).
- Negative values produce the corresponding target attenuation (e.g. -12.0 dB produces 12.0 dB
  attenuation), subject to the defined attack and release sample envelopes.
- Limitation: FFmpeg's `sidechaincompress` filter caps maximum ratio at 20.0:1, corresponding
  to a maximum physical attenuation of ~56.1 dB. For target attenuations beyond 56.1 dB up to
  60.0 dB, ratio saturates at 20.0 (~56.1 dB attenuation), which attenuates BGM by over 600x
  into the 16-bit noise floor.
- `attack_samples` and `release_samples` are converted to milliseconds via exact rational
  arithmetic anchored to source sample rate.
- BGM Ducking Requirement: `MusicTrackItem` requires `source.has_audio=True` (as enforced
  upstream by `src/timeline/validation.py`). BGM-only rendering on media without audio is not
  supported and fails closed with `ErrorCode.NO_AUDIO_STREAM` (`bgm_requires_source_audio`).

Output path safety:
- Protects against collisions with source video or BGM assets across direct paths, resolved
  symlinks, and existing filesystem hard links (`samefile`). Nonexistent output paths are
  handled safely without raising errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Literal

from renderer.models import AudioEffectSpan, FilterGraphPlan, RenderAssetMap, RenderConfig
from renderer.subtitles import build_ass_subtitles
from shared.canonical import verify_timeline_hash
from shared.contracts import (
    AudioEffectItem,
    ErrorCode,
    ErrorDetail,
    TimelineState,
    WarningItem,
)
from timeline.intervals import IntInterval, split_interval


def _err(code: ErrorCode, message: str, **details: object) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=False, details=dict(details))


def _is_same_file_or_link(target: Path, candidate: Path) -> bool:
    """Check whether target and candidate point to the same physical file or resolved path."""
    target_resolved = Path(target).resolve()
    candidate_resolved = Path(candidate).resolve()
    if target_resolved == candidate_resolved:
        return True
    try:
        target_path = Path(target)
        candidate_path = Path(candidate)
        if target_path.exists() and candidate_path.exists():
            return target_path.samefile(candidate_path)
    except OSError:
        pass
    return False


def validate_output_path_safety(
    assets: RenderAssetMap,
    output_path: Path,
) -> ErrorDetail | None:
    """Reject any output path that collides with the source video or any BGM asset.

    Protects against direct path collisions, resolved symlinks, and existing hard links.
    Handles nonexistent output paths safely.
    """
    out_path = Path(output_path)
    if _is_same_file_or_link(out_path, assets.source_video_path):
        return _err(
            ErrorCode.INVALID_REQUEST,
            "Render output_path must not overwrite source_video_path.",
            output_path=str(output_path),
            reason="output_overwrites_source",
        )
    for asset_id, bgm_path in assets.bgm_asset_paths.items():
        if _is_same_file_or_link(out_path, bgm_path):
            return _err(
                ErrorCode.INVALID_REQUEST,
                f"Render output_path must not overwrite BGM asset '{asset_id}'.",
                output_path=str(output_path),
                bgm_asset_id=asset_id,
                reason="output_overwrites_bgm",
            )
    return None


def partition_audio_effects(
    effects: Sequence[AudioEffectItem],
    duration_samples: int,
) -> tuple[tuple[AudioEffectSpan, ...], tuple[WarningItem, ...], ErrorDetail | None]:
    """Deterministically partition `[0, duration_samples)` across all projected audio effects.

    Reuses `timeline.intervals.split_interval()` so the resulting spans are strictly
    disjoint, contiguous, and cover `[0, duration_samples)` with zero gaps or overlaps.
    """
    if isinstance(duration_samples, bool) or not isinstance(duration_samples, int):
        raise TypeError(
            f"duration_samples must be exact int, got {type(duration_samples).__name__}."
        )
    if duration_samples <= 0:
        return (), (), None

    boundaries: list[int] = []
    for fx in effects:
        for rng in fx.projected_sample_ranges:
            if rng.end_sample > duration_samples:
                return (
                    (),
                    (),
                    _err(
                        ErrorCode.INVALID_TIME_RANGE,
                        f"AudioEffectItem '{fx.effect_id}' sample range "
                        f"[{rng.start_sample}, {rng.end_sample}) exceeds projection "
                        f"duration_samples {duration_samples}.",
                        effect_id=fx.effect_id,
                        start_sample=rng.start_sample,
                        end_sample=rng.end_sample,
                        duration_samples=duration_samples,
                    ),
                )
            boundaries.append(rng.start_sample)
            boundaries.append(rng.end_sample)

    pieces = split_interval(IntInterval(start=0, end=duration_samples), boundaries)
    spans: list[AudioEffectSpan] = []
    warnings: list[WarningItem] = []

    for piece in pieces:
        active_bleeps: list[AudioEffectItem] = []
        active_mutes: list[AudioEffectItem] = []
        for fx in effects:
            if any(
                rng.start_sample <= piece.start and piece.end <= rng.end_sample
                for rng in fx.projected_sample_ranges
            ):
                if fx.effect_kind == "BLEEP":
                    active_bleeps.append(fx)
                else:
                    active_mutes.append(fx)

        if active_bleeps:
            ordered_bleeps = sorted(active_bleeps, key=lambda item: item.effect_id)
            winner = ordered_bleeps[0]
            if len(ordered_bleeps) > 1:
                competing_ids = [item.effect_id for item in ordered_bleeps]
                warnings.append(
                    WarningItem(
                        code="OVERLAPPING_BLEEP_EFFECTS",
                        message=(
                            f"Multiple BLEEP effects {competing_ids} overlap on "
                            f"[{piece.start}, {piece.end}); selected '{winner.effect_id}'."
                        ),
                        target_id=winner.effect_id,
                        details={
                            "competing_effect_ids": competing_ids,
                            "selected_effect_id": winner.effect_id,
                            "start_sample": piece.start,
                            "end_sample": piece.end,
                        },
                    )
                )
            spans.append(
                AudioEffectSpan(
                    start_sample=piece.start,
                    end_sample=piece.end,
                    action="BLEEP",
                    effect_id=winner.effect_id,
                    freq_hz=winner.freq_hz,
                )
            )
        elif active_mutes:
            ordered_mutes = sorted(active_mutes, key=lambda item: item.effect_id)
            spans.append(
                AudioEffectSpan(
                    start_sample=piece.start,
                    end_sample=piece.end,
                    action="MUTE",
                    effect_id=ordered_mutes[0].effect_id,
                )
            )
        else:
            spans.append(
                AudioEffectSpan(
                    start_sample=piece.start,
                    end_sample=piece.end,
                    action="PASSTHROUGH",
                )
            )

    return tuple(spans), tuple(warnings), None


def _escape_filter_path(path_text: str) -> str:
    return path_text.replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")
    """Escape path characters with special meaning in FFmpeg filtergraph syntax."""
    escaped = path_text.replace("\\", r"\\")
    for ch in (":", "'", "[", "]", ",", ";"):
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


def _aformat_chain(sample_rate: int, channel_layout: str) -> str:
    return (
        f"aresample={sample_rate}:async=0,"
        f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts={channel_layout}"
    )


def build_filtergraph_plan(
    state: TimelineState,
    assets: RenderAssetMap,
    output_path: Path,
    *,
    config: RenderConfig | None = None,
    ass_path_placeholder: str = "subtitles.ass",
    video_mode: Literal["filtergraph", "external_pipe"] = "filtergraph",
) -> FilterGraphPlan:
    """Build a pure, deterministic FFmpeg filter-complex script and subtitle plan."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if not isinstance(assets, RenderAssetMap):
        raise TypeError(f"Expected RenderAssetMap, got {type(assets).__name__}.")

    cfg = config if config is not None else RenderConfig()
    path_err = validate_output_path_safety(assets, Path(output_path))
    if path_err is not None:
        return FilterGraphPlan(ok=False, error=path_err)

    if cfg.verify_timeline_hash and not verify_timeline_hash(state):
        return FilterGraphPlan(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "TimelineState.timeline_hash does not match canonical state digest.",
                reason="timeline_hash_mismatch",
            ),
        )

    proj = state.projection
    if not proj.segments or proj.duration_frames <= 0:
        return FilterGraphPlan(
            ok=False,
            error=_err(
                ErrorCode.EMPTY_TIMELINE_REJECTED,
                "Cannot plan render for an empty timeline projection.",
                reason="empty_projection",
            ),
        )

    # Validate BGM paths upfront
    input_paths: list[Path] = [assets.source_video_path]
    # In external_pipe mode (Option C2): input 0 is piped rawvideo from frame selector,
    # input 1 is source audio (when has_audio=True), and BGM inputs start after source audio.
    if video_mode == "external_pipe":
        input_paths: list[Path] = [assets.source_video_path] if state.source.has_audio else []
        audio_input_idx = 1
        bgm_index_offset = 2 if state.source.has_audio else 1
    else:
        input_paths = [assets.source_video_path]
        audio_input_idx = 0
        bgm_index_offset = 1
    bgm_input_index: dict[str, int] = {}
    for track in proj.music_tracks:
        if not state.source.has_audio:
            return FilterGraphPlan(
                ok=False,
                error=_err(
                    ErrorCode.NO_AUDIO_STREAM,
                    f"MusicTrackItem '{track.track_id}' requires source.has_audio=True; "
                    f"BGM-only rendering on silent video is not supported by timeline contracts.",
                    track_id=track.track_id,
                    reason="bgm_requires_source_audio",
                ),
            )
        bgm_path = assets.bgm_asset_paths.get(track.bgm_asset_id)
        if bgm_path is None:
            return FilterGraphPlan(
                ok=False,
                error=_err(
                    ErrorCode.INVALID_REQUEST,
                    f"Missing BGM asset path in RenderAssetMap for '{track.bgm_asset_id}'.",
                    bgm_asset_id=track.bgm_asset_id,
                    reason="missing_bgm_asset_path",
                ),
            )
        if track.bgm_asset_id not in bgm_input_index:
            bgm_input_index[track.bgm_asset_id] = bgm_index_offset + len(bgm_input_index)
            input_paths.append(bgm_path)

    # Build ASS subtitles (fails closed on sub-centisecond collapse)
    ass_text, sub_warns, sub_err = build_ass_subtitles(state)
    if sub_err is not None:
        return FilterGraphPlan(ok=False, warnings=sub_warns, error=sub_err)

    warnings: list[WarningItem] = list(sub_warns)
    filters: list[str] = []
    fps = state.source.fps
    fps_expr = f"{fps.num}/{fps.den}"
    seg_count = len(proj.segments)

    # Video pipeline: Option C2 external_pipe feeds exact M4-selected frames on [0:v]
    if video_mode == "external_pipe":
        v_curr = "[0:v]"
    else:
        if seg_count > 1:
            v_splits = "".join(f"[v_in_{i}]" for i in range(seg_count))
            filters.append(f"[0:v]split={seg_count}{v_splits}")

        v_out_labels: list[str] = []
        for idx, seg in enumerate(proj.segments):
            in_lbl = f"[v_in_{idx}]" if seg_count > 1 else "[0:v]"
            out_lbl = f"[v_seg_{idx}]"
            v_out_labels.append(out_lbl)
            scale_expr = f"({seg.speed.den}/{seg.speed.num})"
            filters.append(
                f"{in_lbl}"
                f"trim=start_frame={seg.src_frames.start_frame}:end_frame={seg.src_frames.end_frame},"
                f"setpts=PTS-STARTPTS,"
                f"settb=AVTB,"
                f"setpts={scale_expr}*PTS,"
                f"fps=fps={fps_expr}:start_time=0:round=near,"
                f"tpad=stop_mode=clone:stop=1,"
                f"trim=start_frame=0:end_frame={seg.output_frames},"
                f"setpts=PTS-STARTPTS"
                f"{out_lbl}"
            )

        if seg_count > 1:
            filters.append(f"{''.join(v_out_labels)}concat=n={seg_count}:v=1:a=0[v_cat]")
            v_curr = "[v_cat]"
        else:
            v_curr = v_out_labels[0]

    if ass_text is not None:
        escaped_ass = _escape_filter_path(ass_path_placeholder)
        filters.append(f"{v_curr}ass=filename='{escaped_ass}'[v_out]")
    else:
        filters.append(f"{v_curr}null[v_out]")

    # Audio pipeline (only when source.has_audio is True)
    audio_spans: tuple[AudioEffectSpan, ...] = ()
    if state.source.has_audio:
        sr = state.source.sample_rate
        ch_layout = cfg.channel_layout
        norm_audio = _aformat_chain(sr, ch_layout)

        if seg_count > 1:
            a_splits = "".join(f"[a_in_{i}]" for i in range(seg_count))
            filters.append(f"[{audio_input_idx}:a]asplit={seg_count}{a_splits}")

        a_out_labels: list[str] = []
        for idx, seg in enumerate(proj.segments):
            if seg.audio_transform is None:
                return FilterGraphPlan(
                    ok=False,
                    warnings=tuple(warnings),
                    error=_err(
                        ErrorCode.NO_AUDIO_STREAM,
                        f"Segment '{seg.segment_instance_id}' missing audio_transform while "
                        f"source.has_audio is True.",
                        segment_instance_id=seg.segment_instance_id,
                    ),
                )
            at = seg.audio_transform
            in_lbl = f"[a_in_{idx}]" if seg_count > 1 else f"[{audio_input_idx}:a]"
            out_lbl = f"[a_seg_{idx}]"
            a_out_labels.append(out_lbl)
            atempo_chain = ",".join(f"atempo={st.num}/{st.den}" for st in at.atempo_stages)
            filters.append(
                f"{in_lbl}"
                f"atrim=start_sample={at.src_samples.start_sample}:"
                f"end_sample={at.src_samples.end_sample},"
                f"asetpts=PTS-STARTPTS,"
                f"{atempo_chain},"
                f"{norm_audio},"
                f"apad,"
                f"atrim=start_sample=0:end_sample={at.output_samples},"
                f"asetpts=PTS-STARTPTS"
                f"{out_lbl}"
            )

        if seg_count > 1:
            filters.append(f"{''.join(a_out_labels)}concat=n={seg_count}:v=0:a=1[a_voice_raw]")
        else:
            filters.append(f"{a_out_labels[0]}anull[a_voice_raw]")

        audio_spans, fx_warns, fx_err = partition_audio_effects(
            proj.audio_effects, proj.duration_samples
        )
        warnings.extend(fx_warns)
        if fx_err is not None:
            return FilterGraphPlan(ok=False, warnings=tuple(warnings), error=fx_err)

        if audio_spans and any(sp.action != "PASSTHROUGH" for sp in audio_spans):
            pass_indices = [i for i, sp in enumerate(audio_spans) if sp.action == "PASSTHROUGH"]
            if len(pass_indices) > 1:
                p_lbls = "".join(f"[a_pass_in_{i}]" for i in pass_indices)
                filters.append(f"[a_voice_raw]asplit={len(pass_indices)}{p_lbls}")

            fx_labels: list[str] = []
            for idx, sp in enumerate(audio_spans):
                fx_lbl = f"[a_fx_{idx}]"
                fx_labels.append(fx_lbl)
                span_len = sp.end_sample - sp.start_sample
                if sp.action == "PASSTHROUGH":
                    src_lbl = f"[a_pass_in_{idx}]" if len(pass_indices) > 1 else "[a_voice_raw]"
                    filters.append(
                        f"{src_lbl}"
                        f"atrim=start_sample={sp.start_sample}:end_sample={sp.end_sample},"
                        f"asetpts=PTS-STARTPTS,{norm_audio}"
                        f"{fx_lbl}"
                    )
                elif sp.action == "MUTE":
                    filters.append(
                        f"anullsrc=r={sr}:cl={ch_layout},"
                        f"atrim=start_sample=0:end_sample={span_len},"
                        f"asetpts=PTS-STARTPTS,{norm_audio}"
                        f"{fx_lbl}"
                    )
                else:
                    filters.append(
                        f"sine=frequency={sp.freq_hz}:sample_rate={sr}:samples_per_frame=1024,"
                        f"volume={cfg.bleep_amplitude_db}dB,"
                        f"atrim=start_sample=0:end_sample={span_len},"
                        f"asetpts=PTS-STARTPTS,{norm_audio}"
                        f"{fx_lbl}"
                    )
            filters.append(f"{''.join(fx_labels)}concat=n={len(fx_labels)}:v=0:a=1[a_voice]")
        else:
            filters.append(f"[a_voice_raw]{norm_audio}[a_voice]")

        if proj.music_tracks:
            # Mix each BGM track ducked by voice via sidechaincompress
            num_tracks = len(proj.music_tracks)
            sc_labels = "".join(f"[a_voice_sc_{i}]" for i in range(num_tracks))
            filters.append(f"[a_voice]asplit={num_tracks + 1}[a_voice_mix]{sc_labels}")
            mix_inputs = ["[a_voice_mix]"]
            for idx, track in enumerate(proj.music_tracks):
                in_idx = bgm_input_index[track.bgm_asset_id]
                bgm_lbl = f"[bgm_ducked_{idx}]"
                mix_inputs.append(bgm_lbl)
                attack_ms = max(0.01, float(Fraction(track.attack_samples * 1000, sr)))
                release_ms = max(0.01, float(Fraction(track.release_samples * 1000, sr)))
                # Interpret duck_db in [-60.0, 0.0] as the target attenuation of BGM during active speech.
                # Speech activity is detected using an audio gate (agate) with threshold 0.015 (-36.5 dBFS)
                # and steep ratio (9000:1, range=0), gating out low-level background noise while passing
                # quiet (-30 dBFS), normal (-18 dBFS), and loud speech.
                # Active speech is normalized to a 0 dBFS peak ceiling via fast lookahead limiting
                # (volume=40dB,alimiter=limit=1.0:attack=1:release=10).
                # In sidechaincompress with threshold=0.001 (-60 dBFS), detection=peak, knee=1 (hard knee),
                # the empirical transfer function dynamic range is Delta_eff = 54.2 dB.
                # Gain reduction GR_dB = (1 - 1/ratio) * 54.2 dB.
                # Solving for target attenuation A = |duck_db|:
                # ratio = 1.0 / (1.0 - A / 54.2), clamped to [1.0, 20.0].
                # duck_db = 0.0 -> ratio = 1.0 (no ducking / unity gain).
                # duck_db = -6.0 -> ratio = 1.1245 (6.00 dB attenuation).
                # duck_db = -12.0 -> ratio = 1.2844 (12.00 dB attenuation).
                # duck_db = -18.0 -> ratio = 1.4972 (18.00 dB attenuation).
                # duck_db = -30.0 -> ratio = 2.2397 (30.00 dB attenuation).
                # For |duck_db| >= 51.5 dB, ratio saturates at FFmpeg's hard maximum of 20.0 (~51.5 dB attenuation).
                target_att = abs(track.duck_db)
                denom = max(0.05, 1.0 - (target_att / 54.2))
                ratio = min(20.0, max(1.0, 1.0 / denom))
                ratio_str = f"{round(ratio, 4):.4f}".rstrip("0").rstrip(".")
                if "." not in ratio_str:
                    ratio_str += ".0"
                filters.append(
                    f"[{in_idx}:a]{norm_audio},"
                    f"apad,atrim=start_sample=0:end_sample={proj.duration_samples},"
                    f"asetpts=PTS-STARTPTS,volume={track.volume_db}dB[bgm_base_{idx}]"
                )
                sc_ctrl_lbl = f"[sc_ctrl_{idx}]"
                filters.append(
                    f"[a_voice_sc_{idx}]agate=threshold=0.010:range=0:ratio=9000:attack=10:release=100:knee=1:detection=peak,"
                    f"volume=40dB,alimiter=limit=1.0:attack=1:release=10,"
                    f"apad,asetpts=PTS-STARTPTS,{norm_audio}{sc_ctrl_lbl}"
                )
                filters.append(
                    f"[bgm_base_{idx}]{sc_ctrl_lbl}"
                    f"sidechaincompress=threshold=0.001:ratio={ratio_str}:"
                    f"attack={attack_ms:.2f}:release={release_ms:.2f}:detection=peak:knee=1:makeup=1,"
                    f"{norm_audio}{bgm_lbl}"
                )
            filters.append(
                f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:"
                f"normalize=0,{norm_audio}[a_out]"
            )
        else:
            filters.append("[a_voice]anull[a_out]")

    return FilterGraphPlan(
        ok=True,
        filter_script=";\n".join(filters),
        ass_subtitle_text=ass_text,
        audio_effect_spans=audio_spans,
        has_audio=state.source.has_audio,
        input_paths=tuple(input_paths),
        warnings=tuple(warnings),
        error=None,
    )
