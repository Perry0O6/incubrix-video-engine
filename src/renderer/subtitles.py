"""Deterministic ASS (SubStation Alpha v4+) subtitle generator for M5 rendering.

Timing policy:
- Converts exact rational frame boundaries `f / fps` to ASS centiseconds (10 ms units)
  via `timeline.timing.round_half_up(Fraction(f * fps.den * 100, fps.num))`.
- Never silently extends a caption when `start_cs == end_cs` (e.g., sub-centisecond
  1-frame captions at `> 100 fps`). Any cue that collapses to zero ASS duration fails
  closed with `ErrorCode.RENDER_FAILED`.
"""

from __future__ import annotations

from fractions import Fraction

from shared.contracts import (
    CaptionStyle,
    ErrorCode,
    ErrorDetail,
    PositiveRational,
    TimelineState,
    WarningItem,
)
from timeline.timing import round_half_up

_POSITION_TO_ASS_ALIGNMENT: dict[str, int] = {
    "bottom": 2,
    "center": 5,
    "top": 8,
}


def frame_to_ass_centiseconds(frame: int, fps: PositiveRational) -> int:
    """Convert an exact integer frame boundary to ASS centiseconds via rational half-up."""
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ValueError(f"frame must be a non-negative exact int, got {frame!r}.")
    return round_half_up(Fraction(frame * fps.den * 100, fps.num))


def format_ass_timestamp(centiseconds: int) -> str:
    """Format non-negative integer centiseconds as ASS `H:MM:SS.cc`."""
    if isinstance(centiseconds, bool) or not isinstance(centiseconds, int) or centiseconds < 0:
        raise ValueError(f"centiseconds must be a non-negative int, got {centiseconds!r}.")
    cs = centiseconds % 100
    total_sec = centiseconds // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def _hex_to_ass_bgr(color_hex: str, *, alpha_hex: str = "00") -> str:
    """Convert `#RRGGBB` to ASS `&HAABBGGRR` color string."""
    raw = color_hex.lstrip("#").upper()
    rr, gg, bb = raw[0:2], raw[2:4], raw[4:6]
    return f"&H{alpha_hex}{bb}{gg}{rr}"


def _escape_ass_text(text: str) -> str:
    """Escape special ASS control characters deterministically."""
    escaped = text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
    return escaped.replace("\r\n", r"\N").replace("\n", r"\N")


def _style_line(style_name: str, style: CaptionStyle) -> str:
    primary = _hex_to_ass_bgr(style.color_hex, alpha_hex="00")
    if style.bg_color_hex is not None:
        back = _hex_to_ass_bgr(style.bg_color_hex, alpha_hex="00")
        border_style = 3  # opaque box
        outline = 4
    else:
        back = "&HFF000000"
        border_style = 1  # outline only
        outline = 2
    alignment = _POSITION_TO_ASS_ALIGNMENT[style.position]
    return (
        f"Style: {style_name},{style.font_family},{style.font_size},"
        f"{primary},&H000000FF,{back},{back},"
        f"0,0,0,0,100,100,0,0,{border_style},{outline},0,{alignment},20,20,24,1"
    )


def build_ass_subtitles(
    state: TimelineState,
) -> tuple[str | None, tuple[WarningItem, ...], ErrorDetail | None]:
    """Generate deterministic ASS subtitle text from `state.projection.captions`.

    Returns `(None, (), None)` if no caption has projected cues. Fails closed with
    `ErrorCode.RENDER_FAILED` if any cue collapses to `end_cs <= start_cs`.
    """
    fps = state.source.fps
    style_lines: list[str] = []
    events: list[tuple[int, int, str, str, str]] = []

    for idx, cap in enumerate(state.projection.captions):
        if not cap.projected_cues:
            continue
        style_name = f"CapStyle_{idx}"
        style_lines.append(_style_line(style_name, cap.style))
        escaped_text = _escape_ass_text(cap.text)

        for cue in cap.projected_cues:
            start_f = cue.pres_frames.start_frame
            end_f = cue.pres_frames.end_frame
            start_cs = frame_to_ass_centiseconds(start_f, fps)
            end_cs = frame_to_ass_centiseconds(end_f, fps)
            if end_cs <= start_cs:
                return (
                    None,
                    (),
                    ErrorDetail(
                        code=ErrorCode.RENDER_FAILED,
                        message=(
                            f"Caption '{cap.caption_id}' cue [{start_f}, {end_f}) at "
                            f"{fps.num}/{fps.den} fps collapses to zero ASS centisecond "
                            f"duration ({start_cs} -> {end_cs}) and cannot be represented "
                            f"without silently altering timing."
                        ),
                        retryable=False,
                        details={
                            "caption_id": cap.caption_id,
                            "segment_instance_id": cue.segment_instance_id,
                            "pres_start_frame": start_f,
                            "pres_end_frame": end_f,
                            "fps": f"{fps.num}/{fps.den}",
                            "reason": "sub_centisecond_caption_unrepresentable_in_ass",
                        },
                    ),
                )
            dialogue = (
                f"Dialogue: 0,{format_ass_timestamp(start_cs)},{format_ass_timestamp(end_cs)},"
                f"{style_name},,0,0,0,,{escaped_text}"
            )
            events.append((start_f, end_f, cap.caption_id, cue.segment_instance_id, dialogue))

    if not events:
        return None, (), None

    events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {state.source.width}",
        f"PlayResY: {state.source.height}",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        *style_lines,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *(item[4] for item in events),
        "",
    ]
    return "\n".join(lines), (), None
