"""Per-cue translation status persistence (`translation_state.json`).

Pure stdlib + atomic file writes. Never stores API keys, provider configs, or raw error bodies.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .file_ops import atomic_write_text

STATE_SCHEMA_VERSION = 1
STATE_FILENAME = "translation_state.json"

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_MANUAL = "manual"
STATUS_REVIEW = "review"
VALID_STATUSES = frozenset({STATUS_OK, STATUS_FAILED, STATUS_MANUAL, STATUS_REVIEW})

STATUS_LABELS: dict[str, str] = {
    STATUS_OK: "已翻译",
    STATUS_FAILED: "翻译失败（回退原文）",
    STATUS_MANUAL: "人工校对",
    STATUS_REVIEW: "待复核",
}


def compute_timeline_fingerprint(cues: Sequence[Any]) -> str:
    """Return a short deterministic SHA-256 fingerprint of cue start/end timestamps."""
    parts = [f"{round(float(c.start), 3):.3f}-{round(float(c.end), 3):.3f}" for c in cues]
    payload = "|".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def compute_translation_status(statuses: dict[int, str] | list[str]) -> str:
    """Summarize per-cue statuses into a single task-level translation status."""
    vals = list(statuses.values()) if isinstance(statuses, dict) else list(statuses)
    if not vals:
        return "skipped"
    failed_cnt = sum(1 for s in vals if s == STATUS_FAILED)
    review_cnt = sum(1 for s in vals if s == STATUS_REVIEW)
    if failed_cnt == len(vals):
        return "failed"
    if failed_cnt > 0 or review_cnt > 0:
        return "partial"
    return "completed"


@dataclass
class CueTranslationRecord:
    id: int  # 1-based stable cue ID
    start: float
    end: float
    orig_text: str
    zh_text: str
    status: str = STATUS_OK

    def to_dict(self) -> dict[str, Any]:
        st = self.status if self.status in VALID_STATUSES else STATUS_OK
        return {
            "id": int(self.id),
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "orig_text": str(self.orig_text or ""),
            "zh_text": str(self.zh_text or ""),
            "status": st,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CueTranslationRecord":
        st = str(data.get("status") or STATUS_OK).strip().lower()
        if st not in VALID_STATUSES:
            st = STATUS_OK
        return cls(
            id=int(data["id"]),
            start=float(data.get("start") or 0.0),
            end=float(data.get("end") or 0.0),
            orig_text=str(data.get("orig_text") or ""),
            zh_text=str(data.get("zh_text") or ""),
            status=st,
        )


@dataclass
class TranslationState:
    task_id: str = ""
    parent_task_id: str = ""
    task_type: str = "transcribe"
    output_mode: str = "bilingual"
    translation_model: str = ""
    translation_protocol: str = "line_legacy"
    glossary_id: str = ""
    glossary_name: str = ""
    context_window: int = 4
    failed_cue_ids: list[int] = field(default_factory=list)
    translation_status: str = "completed"
    target_file: str = ""
    target_role: str = ""
    raw_file: str = ""
    output_files: dict[str, str] = field(default_factory=dict)
    timeline_fingerprint: str = ""
    cues: list[CueTranslationRecord] = field(default_factory=list)
    updated_at: int = field(default_factory=lambda: int(time.time()))

    def refresh_summary(self) -> None:
        self.failed_cue_ids = [c.id for c in self.cues if c.status == STATUS_FAILED]
        self.translation_status = compute_translation_status([c.status for c in self.cues])
        if self.cues:
            self.timeline_fingerprint = compute_timeline_fingerprint(self.cues)
        self.updated_at = int(time.time())

    def to_dict(self) -> dict[str, Any]:
        self.refresh_summary()
        out_files = {
            str(k): Path(str(v)).name
            for k, v in (self.output_files or {}).items()
            if str(k).strip() and str(v).strip()
        }
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "task_id": str(self.task_id or ""),
            "parent_task_id": str(self.parent_task_id or ""),
            "task_type": str(self.task_type or "transcribe"),
            "output_mode": str(self.output_mode or "bilingual"),
            "translation_model": str(self.translation_model or ""),
            "translation_protocol": str(self.translation_protocol or "line_legacy"),
            "glossary_id": str(self.glossary_id or ""),
            "glossary_name": str(self.glossary_name or ""),
            "context_window": int(self.context_window),
            "failed_cue_ids": [int(x) for x in self.failed_cue_ids],
            "translation_status": str(self.translation_status or "completed"),
            "target_file": Path(self.target_file).name if self.target_file else "",
            "target_role": str(self.target_role or ""),
            "raw_file": Path(self.raw_file).name if self.raw_file else "",
            "output_files": out_files,
            "timeline_fingerprint": str(self.timeline_fingerprint or ""),
            "updated_at": int(self.updated_at),
            "cues": [c.to_dict() for c in self.cues],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranslationState":
        raw_cues = data.get("cues") or []
        cues: list[CueTranslationRecord] = []
        for item in raw_cues:
            if isinstance(item, dict) and "id" in item:
                try:
                    cues.append(CueTranslationRecord.from_dict(item))
                except (TypeError, ValueError):
                    continue
        raw_out_files = data.get("output_files")
        out_files: dict[str, str] = {}
        if isinstance(raw_out_files, dict):
            for k, v in raw_out_files.items():
                ks = str(k).strip()
                vs = str(v).strip()
                if ks and vs:
                    out_files[ks] = Path(vs).name
        target_raw = str(data.get("target_file") or "").strip()
        raw_raw = str(data.get("raw_file") or "").strip()
        st = cls(
            task_id=str(data.get("task_id") or ""),
            parent_task_id=str(data.get("parent_task_id") or ""),
            task_type=str(data.get("task_type") or "transcribe"),
            output_mode=str(data.get("output_mode") or "bilingual"),
            translation_model=str(data.get("translation_model") or ""),
            translation_protocol=str(data.get("translation_protocol") or "line_legacy"),
            glossary_id=str(data.get("glossary_id") or ""),
            glossary_name=str(data.get("glossary_name") or ""),
            context_window=0 if data.get("context_window") is None else int(data["context_window"]),
            failed_cue_ids=[int(x) for x in (data.get("failed_cue_ids") or []) if isinstance(x, (int, str)) and str(x).isdigit()],
            translation_status=str(data.get("translation_status") or "completed"),
            target_file=Path(target_raw).name if target_raw else "",
            target_role=str(data.get("target_role") or "").strip().lower(),
            raw_file=Path(raw_raw).name if raw_raw else "",
            output_files=out_files,
            timeline_fingerprint=str(data.get("timeline_fingerprint") or "").strip(),
            cues=cues,
            updated_at=int(data.get("updated_at") or int(time.time())),
        )
        if st.cues:
            st.failed_cue_ids = [c.id for c in st.cues if c.status == STATUS_FAILED]
        return st


def state_path_for_srt(srt_path: str | Path) -> Path:
    return Path(srt_path).parent / STATE_FILENAME


def per_file_state_path(srt_path: str | Path) -> Path:
    p = Path(srt_path)
    return p.with_name(f"{p.stem}.state.json")


def serialize_translation_state(state: TranslationState) -> str:
    return json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n"


def save_translation_state(
    path: str | Path,
    state: TranslationState,
    *,
    cancel_event: threading.Event | None = None,
) -> Path:
    payload = serialize_translation_state(state)
    return atomic_write_text(
        path,
        payload,
        encoding="utf-8",
        allow_empty=False,
        cancel_event=cancel_event,
    )


def _read_state_file(path: Path) -> TranslationState | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        return TranslationState.from_dict(data)
    except (OSError, ValueError, TypeError):
        return None


def _read_task_manifest_role(srt_path: Path) -> tuple[str, str]:
    """Read sibling `task.json` outputs manifest and return `(manifest_role, output_mode)`.

    `manifest_role` is one of `{"raw", "bilingual", "zh", ""}`. Never guesses by filename.
    """
    meta_path = srt_path.parent / "task.json"
    if not meta_path.is_file():
        return "", ""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return "", ""
    if not isinstance(meta, dict):
        return "", ""
    outputs = meta.get("outputs")
    if not isinstance(outputs, dict):
        return "", ""
    out_mode = str(meta.get("output_mode") or "").strip().lower()
    target_low = srt_path.name.lower()

    raw_name = Path(str(outputs.get("raw_srt") or "")).name.lower() if outputs.get("raw_srt") else ""
    bi_name = Path(str(outputs.get("bilingual_srt") or "")).name.lower() if outputs.get("bilingual_srt") else ""
    zh_name = Path(str(outputs.get("zh_srt") or "")).name.lower() if outputs.get("zh_srt") else ""
    prim_name = Path(str(outputs.get("primary_srt") or "")).name.lower() if outputs.get("primary_srt") else ""

    if raw_name and target_low == raw_name:
        return "raw", out_mode
    if bi_name and target_low == bi_name:
        return "bilingual", out_mode
    if zh_name and target_low == zh_name:
        return "zh", out_mode
    if prim_name and target_low == prim_name:
        if out_mode == "raw-only":
            return "raw", out_mode
        return ("zh" if out_mode == "zh-only" else "bilingual"), out_mode
    return "", out_mode


def _timeline_matches(state: TranslationState, cues: Sequence[Any]) -> bool:
    if len(state.cues) != len(cues):
        return False
    expected_fp = state.timeline_fingerprint or compute_timeline_fingerprint(state.cues)
    actual_fp = compute_timeline_fingerprint(cues)
    return bool(expected_fp and expected_fp == actual_fp)


def load_bound_translation_state(
    srt_path: str | Path,
    cues: Sequence[Any],
) -> tuple[TranslationState | None, str, Path | None]:
    """Load translation state strictly bound to `srt_path`, its output role, and cue timeline.

    Returns `(state, role, writable_state_path)` where `role` is one of
    `{"bilingual", "zh", "raw", "unmanaged"}`.
    """
    p = Path(srt_path)
    target_low = p.name.lower()
    manifest_role, manifest_mode = _read_task_manifest_role(p)
    if manifest_role == "raw":
        return None, "raw", None

    # 1. Check dedicated per-file state first (e.g. secondary zh.srt in a bilingual task)
    pf_path = per_file_state_path(p)
    pf_state = _read_state_file(pf_path)
    if pf_state is not None:
        pf_target = (pf_state.target_file or "").lower()
        if pf_target == target_low and _timeline_matches(pf_state, cues):
            role = pf_state.target_role if pf_state.target_role in ("bilingual", "zh") else (
                manifest_role if manifest_role in ("bilingual", "zh") else (
                    "zh" if pf_state.output_mode == "zh-only" else "bilingual"
                )
            )
            pf_state.target_file = p.name
            pf_state.target_role = role
            pf_state.output_mode = "zh-only" if role == "zh" else "bilingual"
            return pf_state, role, pf_path

    # 2. Check directory translation_state.json with strict ownership + timeline checks
    dir_state_path = state_path_for_srt(p)
    state = _read_state_file(dir_state_path)
    if state is None:
        return None, (manifest_role or "unmanaged"), None

    if state.raw_file and target_low == state.raw_file.lower():
        return None, "raw", None

    if not _timeline_matches(state, cues):
        return None, (manifest_role or "unmanaged"), None

    role = ""
    writable_path: Path | None = None
    if state.target_file:
        if target_low == state.target_file.lower():
            role = state.target_role if state.target_role in ("bilingual", "zh") else (
                manifest_role if manifest_role in ("bilingual", "zh") else (
                    "zh" if state.output_mode == "zh-only" else "bilingual"
                )
            )
            writable_path = dir_state_path
        elif (
            state.output_files.get("zh")
            and target_low == Path(state.output_files["zh"]).name.lower()
        ):
            # Secondary zh-only SRT inside a bilingual task gets its own isolated state file
            cloned = copy.deepcopy(state)
            cloned.target_file = p.name
            cloned.target_role = "zh"
            cloned.output_mode = "zh-only"
            return cloned, "zh", pf_path
        elif (
            state.output_files.get("bilingual")
            and target_low == Path(state.output_files["bilingual"]).name.lower()
        ):
            role = "bilingual"
            writable_path = dir_state_path
        else:
            return None, "unmanaged", None
    else:
        # Legacy state without target_file: require explicit task.json manifest proof
        if manifest_role not in ("bilingual", "zh"):
            return None, "unmanaged", None
        role = manifest_role
        if manifest_role == "zh" and manifest_mode == "bilingual":
            cloned = copy.deepcopy(state)
            cloned.target_file = p.name
            cloned.target_role = "zh"
            cloned.output_mode = "zh-only"
            return cloned, "zh", pf_path
        writable_path = dir_state_path

    state.target_file = p.name
    state.target_role = role
    state.output_mode = "zh-only" if role == "zh" else "bilingual"
    return state, role, writable_path


def load_translation_state(path_or_dir: str | Path) -> TranslationState | None:
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / STATE_FILENAME
    elif p.name != STATE_FILENAME:
        p = p.parent / STATE_FILENAME
    return _read_state_file(p)
