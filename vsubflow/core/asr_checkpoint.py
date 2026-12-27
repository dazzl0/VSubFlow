"""Incremental chunk checkpointing for long-recording ASR (pure stdlib + atomic writes)."""
from __future__ import annotations

import hashlib
import json
import math
import time
import wave
from pathlib import Path
from typing import Any, Sequence

from .file_ops import atomic_write_text
from .srt import Cue

CHECKPOINT_SCHEMA_VERSION = 2
_STREAM_CHUNK_BYTES = 1024 * 1024
_WAV_HASH_FRAMES = 16000 * 60


def stream_file_sha256(path: str | Path, *, chunk_bytes: int = _STREAM_CHUNK_BYTES) -> str:
    """Compute full SHA-256 of a file using bounded streaming reads (no full-file load)."""
    h = hashlib.sha256()
    try:
        with Path(path).open("rb") as fp:
            while True:
                buf = fp.read(chunk_bytes)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    except OSError:
        return ""


def compute_wav_pcm_digest(wav_path: str | Path, *, frames_per_read: int = _WAV_HASH_FRAMES) -> str:
    """Compute full SHA-256 over WAV header parameters and all decoded PCM frames by streaming."""
    h = hashlib.sha256()
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            framerate = int(wf.getframerate())
            nframes = int(wf.getnframes())
            h.update(f"ch={channels}|sw={sampwidth}|sr={framerate}|nf={nframes}|".encode("utf-8"))
            step = max(1, int(frames_per_read))
            while True:
                frames = wf.readframes(step)
                if not frames:
                    break
                h.update(frames)
        return h.hexdigest()
    except (OSError, wave.Error, EOFError):
        return ""


def compute_asr_fingerprint(
    media_path: str | Path,
    *,
    tier: str,
    language: str,
    chunk_sec: float,
    overlap_sec: float,
    extra_info: str = "",
    pcm_digest: str = "",
) -> str:
    """Compute a full-content + settings fingerprint; returns '' if content cannot be read."""
    content_hash = (pcm_digest or "").strip().lower()
    if not content_hash:
        content_hash = stream_file_sha256(media_path)
    if not content_hash:
        return ""
    h = hashlib.sha256()
    prompt_sig = hashlib.sha256((extra_info or "").strip().encode("utf-8")).hexdigest()[:12]
    h.update(
        f"v={CHECKPOINT_SCHEMA_VERSION}|tier={tier}|lang={language}|"
        f"chunk={round(float(chunk_sec), 1):.1f}|ov={round(float(overlap_sec), 1):.1f}|"
        f"prompt={prompt_sig}|content={content_hash}".encode("utf-8")
    )
    return h.hexdigest()[:32]


class ASRCheckpointStore:
    """Persist completed ASR chunks atomically under cache_dir/asr_checkpoints/."""

    def __init__(self, checkpoint_dir: str | Path, fingerprint: str) -> None:
        self.dir = Path(checkpoint_dir)
        self.fingerprint = (fingerprint or "").strip()
        self.path = self.dir / f"{self.fingerprint}.json" if self.fingerprint else self.dir / "_disabled.json"
        self._completed: dict[int, list[Cue]] = {}

    @staticmethod
    def _serialize_plan(plan: Sequence[tuple[int, int, int]]) -> list[list[int]]:
        return [[int(a), int(b)] for a, b, _sr in plan]

    def load_matching(
        self,
        total_frames: int,
        sample_rate: int,
        chunk_plan: Sequence[tuple[int, int, int]],
    ) -> dict[int, list[Cue]]:
        """Load completed chunk cues only when fingerprint, audio length, and plan match exactly."""
        if not self.fingerprint or not self.path.is_file():
            self._completed = {}
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self._completed = {}
            return {}
        if not isinstance(data, dict):
            self._completed = {}
            return {}
        try:
            raw_total = data.get("total_frames")
            raw_sr = data.get("sample_rate")
            if (
                isinstance(raw_total, bool)
                or isinstance(raw_sr, bool)
                or not isinstance(raw_total, (int, str))
                or not isinstance(raw_sr, (int, str))
            ):
                self._completed = {}
                return {}
            saved_total = int(raw_total)
            saved_sr = int(raw_sr)
        except (TypeError, ValueError):
            self._completed = {}
            return {}

        if (
            data.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
            or data.get("fingerprint") != self.fingerprint
            or saved_total != int(total_frames)
            or saved_sr != int(sample_rate)
            or data.get("chunks") != self._serialize_plan(chunk_plan)
        ):
            self._completed = {}
            return {}

        raw_done = data.get("completed_chunks")
        if not isinstance(raw_done, dict):
            self._completed = {}
            return {}
        loaded: dict[int, list[Cue]] = {}
        for k, raw_cues in raw_done.items():
            try:
                cidx = int(k)
            except (TypeError, ValueError):
                continue
            if not (0 <= cidx < len(chunk_plan)) or not isinstance(raw_cues, list):
                continue
            cues: list[Cue] = []
            corrupt = False
            for item in raw_cues:
                if not isinstance(item, dict) or "start" not in item or "end" not in item:
                    corrupt = True
                    break
                try:
                    st = float(item["start"])
                    ed = float(item["end"])
                except (TypeError, ValueError):
                    corrupt = True
                    break
                if not (math.isfinite(st) and math.isfinite(ed)) or st < 0.0 or ed < st:
                    corrupt = True
                    break
                cues.append(Cue(start=st, end=ed, text=str(item.get("text") or "")))
            if corrupt:
                # Drop corrupted chunk so it re-transcribes instead of silently becoming empty
                continue
            loaded[cidx] = cues
        self._completed = loaded
        return dict(self._completed)

    def save_chunk(
        self,
        chunk_idx: int,
        cues: Sequence[Cue],
        total_frames: int,
        sample_rate: int,
        chunk_plan: Sequence[tuple[int, int, int]],
    ) -> Path:
        if not self.fingerprint:
            raise ValueError("缺少可靠的音频内容指纹，已禁用检查点写入")
        self._completed[int(chunk_idx)] = [Cue(start=c.start, end=c.end, text=c.text) for c in cues]
        payload: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "fingerprint": self.fingerprint,
            "total_frames": int(total_frames),
            "sample_rate": int(sample_rate),
            "chunks": self._serialize_plan(chunk_plan),
            "completed_chunks": {
                str(idx): [
                    {"start": round(c.start, 3), "end": round(c.end, 3), "text": c.text}
                    for c in clist
                ]
                for idx, clist in sorted(self._completed.items())
            },
            "updated_at": int(time.time()),
        }
        return atomic_write_text(
            self.path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            allow_empty=False,
        )

    def clear(self) -> None:
        self._completed = {}
        if not self.fingerprint:
            return
        try:
            if self.path.is_file():
                self.path.unlink()
        except OSError:
            pass
