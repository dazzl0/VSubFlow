"""ASS v4+, LRC, and TXT subtitle export with WYSIWYG style fidelity."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from .config import DEFAULT_VIDEO_SUB_STYLE
from .srt import Cue, format_short_time, split_bilingual

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def filter_cue_text(text: str, bilingual_mode: str = "both") -> tuple[str, str]:
    """Filter a cue into (primary, secondary) according to bilingual_mode ('both' | 'zh' | 'orig')."""
    primary, secondary = split_bilingual(text)
    mode = (bilingual_mode or "both").strip().lower()
    if mode == "zh":
        return primary, ""
    if mode == "orig":
        return (secondary or primary), ""
    return primary, secondary


def hex_to_ass_color(hex_color: str, opacity_pct: int = 100) -> str:
    """Convert CSS #RRGGBB + opacity(0=transparent..100=opaque) to ASS &HAABBGGRR.

    Note: In ASS v4+, AA is inverted transparency: 00 = fully opaque, FF = fully transparent.
    """
    raw = (hex_color or "#FFFFFF").strip()
    m = _HEX_RE.match(raw)
    if m:
        digits = m.group(1)
        if len(digits) == 3:
            digits = "".join(ch * 2 for ch in digits)
        r = int(digits[0:2], 16)
        g = int(digits[2:4], 16)
        b = int(digits[4:6], 16)
    else:
        r, g, b = 255, 255, 255

    pct = max(0, min(100, int(round(opacity_pct))))
    ass_alpha = int(round((100 - pct) * 255 / 100.0))
    return f"&H{ass_alpha:02X}{b:02X}{g:02X}{r:02X}"


def hex_to_ass_bgr(hex_color: str) -> str:
    """Convert CSS #RRGGBB to inline ASS color tag value &HBBGGRR&."""
    full = hex_to_ass_color(hex_color, 100)
    # Strip &HAA -> keep BBGGRR
    return f"&H{full[4:]}&"


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc (centiseconds)."""
    total_cs = int(round(max(0.0, float(seconds)) * 100.0))
    cs = total_cs % 100
    total_s = total_cs // 100
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape literal backslashes and curly braces in cue text for safe ASS rendering."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Prevent literal backslashes from forming \N, \n, \h, or \{ override sequences in libass
    s = s.replace("\\", "\\\u200b")
    s = s.replace("{", r"\{").replace("}", r"\}")
    s = s.replace("\n", r"\N")
    return s


def _is_bold(font_weight: Any) -> bool:
    if isinstance(font_weight, bool):
        return font_weight
    if isinstance(font_weight, (int, float)):
        return font_weight >= 600
    w = str(font_weight or "bold").strip().lower()
    return w in ("bold", "semibold", "demibold", "extrabold", "black", "600", "700", "800", "900", "true", "1")


def build_ass_text(
    cues: Iterable[Cue],
    style: dict[str, Any] | None = None,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    extra_title: str = "",
    total_duration: float = 0.0,
) -> str:
    """Render Cue objects into a complete standards-compliant ASS v4+ script string."""
    st = dict(DEFAULT_VIDEO_SUB_STYLE)
    if isinstance(style, dict):
        st.update(style)

    res_x = max(320, int(play_res_x or 1920))
    res_y = max(240, int(play_res_y or 1080))
    scale = max(0.25, res_y / 1080.0)

    font_family = str(st.get("fontFamily") or "Microsoft YaHei UI").replace(",", " ").strip() or "Microsoft YaHei UI"
    bold_flag = -1 if _is_bold(st.get("fontWeight", "bold")) else 0
    font_size = max(12, int(round(float(st.get("fontSize", 34)) * scale)))
    sec_scale_pct = max(40, min(120, int(st.get("secondaryScale", 74))))
    sec_font_size = max(10, int(round(font_size * sec_scale_pct / 100.0)))

    primary_color = hex_to_ass_color(str(st.get("color") or "#FFFFFF"), 100)
    secondary_color = hex_to_ass_color(str(st.get("secondaryColor") or "#DCE1EB"), 100)
    secondary_bgr = hex_to_ass_bgr(str(st.get("secondaryColor") or "#DCE1EB"))

    outline_width = round(max(0.0, float(st.get("outlineWidth", 3))) * scale, 2)
    shadow_depth = round(max(0.0, float(st.get("shadow", 2))) * scale, 2)
    bg_transparent = bool(st.get("bgTransparent", True))
    bg_alpha = max(0, min(100, int(st.get("bgAlpha", 55))))
    bg_color = str(st.get("bgColor") or "#090A0D")
    outline_color = str(st.get("outlineColor") or "#000000")

    if not bg_transparent and bg_alpha > 5:
        border_style = 3  # Opaque box in ASS/libass
        # In libass BorderStyle=3, OutlineColour is the box fill and Outline is box padding.
        outline_ass = hex_to_ass_color(bg_color, bg_alpha)
        back_ass = hex_to_ass_color(bg_color, bg_alpha)
        eff_outline = round(max(outline_width, 6.0 * scale), 2)
        eff_shadow = 0
    else:
        border_style = 1  # Outline + drop shadow
        outline_ass = hex_to_ass_color(outline_color, 100)
        back_ass = hex_to_ass_color("#000000", 55)
        eff_outline = outline_width
        eff_shadow = shadow_depth

    align_map = {"left": 1, "center": 2, "right": 3}
    alignment = align_map.get(str(st.get("align") or "center").strip().lower(), 2)
    margin_v = max(0, int(round(float(st.get("marginV", 48)) * scale)))
    margin_lr = max(20, int(round(48 * scale)))
    bilingual_mode = str(st.get("bilingualMode") or "both").strip().lower()

    header = [
        "[Script Info]",
        "; Generated by VSubFlow",
        "ScriptType: v4.00+",
        f"PlayResX: {res_x}",
        f"PlayResY: {res_y}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Primary,{font_family},{font_size},{primary_color},{secondary_color},{outline_ass},{back_ass},"
        f"{bold_flag},0,0,0,100,100,0,0,{border_style},{eff_outline},{eff_shadow},"
        f"{alignment},{margin_lr},{margin_lr},{margin_v},1",
        f"Style: Secondary,{font_family},{sec_font_size},{secondary_color},{secondary_color},{outline_ass},{back_ass},"
        f"{bold_flag},0,0,0,100,100,0,0,{border_style},{eff_outline},{eff_shadow},"
        f"{alignment},{margin_lr},{margin_lr},{margin_v},1",
    ]

    cue_list = list(cues)

    if extra_title:
        title_size = max(14, int(round(24 * scale)))
        title_color = hex_to_ass_color("#A6B0C3", 90)
        title_outline = hex_to_ass_color("#090A0D", 80)
        title_margin_v = max(24, int(round(42 * scale)))
        header.append(
            f"Style: TrackTitle,{font_family},{title_size},{title_color},{title_color},{title_outline},{title_outline},"
            f"-1,0,0,0,100,100,0,0,1,{round(1.5 * scale, 2)},0,8,{margin_lr},{margin_lr},{title_margin_v},1"
        )

    header.extend([
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])

    events: list[str] = []
    if extra_title:
        max_end = total_duration
        if cue_list:
            max_end = max(max_end, max(c.end for c in cue_list))
        if max_end <= 0:
            max_end = 3600.0
        events.append(
            f"Dialogue: 0,0:00:00.00,{format_ass_time(max_end)},TrackTitle,,0,0,0,,{escape_ass_text(extra_title)}"
        )

    for cue in cue_list:
        p, s = filter_cue_text(cue.text, bilingual_mode)
        if not p and not s:
            continue
        start_s = format_ass_time(cue.start)
        end_s = format_ass_time(max(cue.end, cue.start + 0.05))
        if p and s:
            body = f"{escape_ass_text(p)}\\N{{\\fs{sec_font_size}\\1c{secondary_bgr}}}{escape_ass_text(s)}"
        else:
            body = escape_ass_text(p or s)
        events.append(f"Dialogue: 1,{start_s},{end_s},Primary,,0,0,0,,{body}")

    return "\n".join(header + events) + "\n"


def write_ass(
    path: str | Path,
    cues: list[Cue],
    style: dict[str, Any] | None = None,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    *,
    cancel_event=None,
    allow_empty: bool = False,
) -> Path:
    """Write cues atomically to a standards-compliant ASS v4+ file (UTF-8)."""
    from .file_ops import atomic_write_text

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("导出已取消")
    content = build_ass_text(cues, style=style, play_res_x=play_res_x, play_res_y=play_res_y)
    return atomic_write_text(
        path,
        content,
        encoding="utf-8",
        allow_empty=allow_empty,
        cancel_event=cancel_event,
    )


def format_lrc_time(seconds: float) -> str:
    """Format seconds as LRC timestamp [mm:ss.xx]."""
    total_cs = int(round(max(0.0, float(seconds)) * 100.0))
    cs = total_cs % 100
    total_s = total_cs // 100
    sec = total_s % 60
    mins = total_s // 60
    return f"[{mins:02d}:{sec:02d}.{cs:02d}]"


def write_lrc(
    path: str | Path,
    cues: list[Cue],
    *,
    cancel_event=None,
    allow_empty: bool = False,
) -> Path:
    """Write cues atomically to a standard [mm:ss.xx] LRC lyrics file (UTF-8)."""
    from .file_ops import atomic_write_text

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("导出已取消")
    lines: list[str] = []
    for cue in cues:
        ts = format_lrc_time(cue.start)
        parts = [ln.strip() for ln in (cue.text or "").replace("\r\n", "\n").split("\n") if ln.strip()]
        for part in parts:
            lines.append(f"{ts}{part}")
    text = "\n".join(lines) + ("\n" if lines else "")
    return atomic_write_text(
        path,
        text,
        encoding="utf-8",
        allow_empty=allow_empty,
        cancel_event=cancel_event,
    )


def write_txt(
    path: str | Path,
    cues: list[Cue],
    with_timestamps: bool = False,
    *,
    cancel_event=None,
    allow_empty: bool = False,
) -> Path:
    """Write cues atomically to a plain UTF-8 text transcript (optionally with timestamps)."""
    from .file_ops import atomic_write_text

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("导出已取消")
    blocks: list[str] = []
    for cue in cues:
        parts = [ln.strip() for ln in (cue.text or "").replace("\r\n", "\n").split("\n") if ln.strip()]
        if not parts:
            continue
        if with_timestamps:
            prefix = f"[{format_short_time(cue.start)} - {format_short_time(cue.end)}] "
            if len(parts) == 1:
                blocks.append(prefix + parts[0])
            else:
                blocks.append(prefix + parts[0] + "\n" + "\n".join("  " + ln for ln in parts[1:]))
        else:
            blocks.append("\n".join(parts))
    sep = "\n\n" if any("\n" in b for b in blocks) else "\n"
    text = sep.join(blocks) + ("\n" if blocks else "")
    return atomic_write_text(
        path,
        text,
        encoding="utf-8",
        allow_empty=allow_empty,
        cancel_event=cancel_event,
    )
