"""Robust SRT parsing, writing, bilingual helpers, and O(log N) cue lookup."""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_TIME_RE = re.compile(
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


@dataclass(slots=True)
class Cue:
    start: float  # seconds
    end: float    # seconds
    text: str

    def primary_and_secondary(self) -> tuple[str, str]:
        return split_bilingual(self.text)


def format_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    s = max(0.0, float(seconds))
    total_ms = int(round(s * 1000.0))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def format_short_time(seconds: float) -> str:
    """Format seconds for player UI (MM:SS or H:MM:SS)."""
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def split_bilingual(text: str) -> tuple[str, str]:
    """Split a cue into (primary, secondary) lines when multiline."""
    if not text:
        return "", ""
    parts = [p.strip() for p in text.replace("\r\n", "\n").split("\n") if p.strip()]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


def parse_srt_text(raw: str) -> list[Cue]:
    """Parse SRT content into time-sorted Cue objects."""
    if not raw:
        return []
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    cues: list[Cue] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.rstrip() for ln in block.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        tm_idx = -1
        match = None
        for i, ln in enumerate(lines[:3]):
            m = _TIME_RE.search(ln)
            if m:
                tm_idx = i
                match = m
                break
        if match is None or tm_idx < 0:
            continue
        g = [int(x) for x in match.groups()]
        # Pad 1-2 digit milliseconds if present (e.g. ,5 -> 500ms)
        ms_s = match.group(4).ljust(3, "0")[:3]
        ms_e = match.group(8).ljust(3, "0")[:3]
        start = g[0] * 3600 + g[1] * 60 + g[2] + int(ms_s) / 1000.0
        end = g[4] * 3600 + g[5] * 60 + g[6] + int(ms_e) / 1000.0
        if end < start:
            end = start + 0.5
        body = "\n".join(ln.strip() for ln in lines[tm_idx + 1 :]).strip()
        if body:
            cues.append(Cue(start=start, end=end, text=body))

    cues.sort(key=lambda c: (c.start, c.end))
    return cues


def parse_srt(path: str | Path) -> list[Cue]:
    """Load an SRT file from disk (UTF-8 / fallback GBK/replace)."""
    p = Path(path)
    if not p.is_file():
        return []
    raw_bytes = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return parse_srt_text(raw_bytes.decode(enc))
        except UnicodeDecodeError:
            continue
    return parse_srt_text(raw_bytes.decode("utf-8", errors="replace"))


def format_srt(cues: Iterable[Cue]) -> str:
    """Serialize Cue objects to standard SRT text."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, 1):
        blocks.append(
            f"{idx}\n{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}\n{cue.text.strip()}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_srt(
    path: str | Path,
    cues: Iterable[Cue],
    *,
    cancel_event=None,
    allow_empty: bool = True,
) -> Path:
    """Write cues atomically to an SRT file using UTF-8."""
    from .file_ops import atomic_write_text

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("导出已取消")
    content = format_srt(cues)
    return atomic_write_text(
        path,
        content,
        encoding="utf-8",
        allow_empty=allow_empty,
        cancel_event=cancel_event,
    )


def merge_bilingual(raw_cues: list[Cue], zh_cues: list[Cue], zh_first: bool = True) -> list[Cue]:
    """Merge original and translated cue lists into bilingual cues."""
    out: list[Cue] = []
    count = min(len(raw_cues), len(zh_cues))
    for i in range(count):
        orig = raw_cues[i].text.replace("\n", " ").strip()
        zh = zh_cues[i].text.replace("\n", " ").strip()
        if zh and orig and zh != orig:
            merged = f"{zh}\n{orig}" if zh_first else f"{orig}\n{zh}"
        else:
            merged = zh or orig
        out.append(Cue(start=raw_cues[i].start, end=raw_cues[i].end, text=merged))
    if len(raw_cues) > count:
        out.extend(raw_cues[count:])
    return out


class SubtitleIndex:
    """Fast O(log N) subtitle timeline lookup with optional time offset."""

    def __init__(self, cues: list[Cue] | None = None) -> None:
        self._cues: list[Cue] = []
        self._starts: list[float] = []
        self.set_cues(cues or [])

    @property
    def cues(self) -> list[Cue]:
        return self._cues

    def __len__(self) -> int:
        return len(self._cues)

    def set_cues(self, cues: list[Cue]) -> None:
        self._cues = sorted(cues, key=lambda c: (c.start, c.end))
        self._starts = [c.start for c in self._cues]

    def load_file(self, path: str | Path) -> int:
        self.set_cues(parse_srt(path))
        return len(self._cues)

    def index_at(self, seconds: float, offset_ms: float = 0.0) -> int:
        """Return active cue index at timestamp, or -1 if between cues."""
        if not self._cues:
            return -1
        t = seconds - (offset_ms / 1000.0)
        pos = bisect.bisect_right(self._starts, t) - 1
        if 0 <= pos < len(self._cues):
            c = self._cues[pos]
            if c.start <= t < c.end:
                return pos
        # Handle tiny overlap from an earlier cue
        for back in (pos - 1, pos - 2):
            if 0 <= back < len(self._cues):
                c = self._cues[back]
                if c.start <= t < c.end:
                    return back
        return -1

    def text_at(self, seconds: float, offset_ms: float = 0.0) -> tuple[str, str, int]:
        """Return (current_text, next_text, active_index) at timestamp."""
        if not self._cues:
            return "", "", -1
        t = seconds - (offset_ms / 1000.0)
        pos = bisect.bisect_right(self._starts, t) - 1
        if 0 <= pos < len(self._cues):
            cur = self._cues[pos]
            if cur.start <= t < cur.end:
                nxt = self._cues[pos + 1].text if pos + 1 < len(self._cues) else ""
                return cur.text, nxt, pos
        # Check overlapping previous cue
        if pos - 1 >= 0 and self._cues[pos - 1].start <= t < self._cues[pos - 1].end:
            cur = self._cues[pos - 1]
            nxt = self._cues[pos].text if pos < len(self._cues) else ""
            return cur.text, nxt, pos - 1
        # Between cues: show upcoming cue as preview
        nxt_idx = pos + 1
        if 0 <= nxt_idx < len(self._cues):
            return "", self._cues[nxt_idx].text, -1
        return "", "", -1
