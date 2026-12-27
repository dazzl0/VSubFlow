"""Lightweight pure-Python streamer glossary storage and batch-scoped term matching.

Zero external NLP dependencies (no Sudachi, no pyopenjtalk, no PyTorch).
Uses longest-form-first span masking, short-katakana boundary checks, Latin word
boundaries, and safe hiragana/katakana folding to inject ONLY matched terms.
"""
from __future__ import annotations

import json
import re
import secrets
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .file_ops import atomic_write_text

GLOSSARY_SCHEMA_VERSION = 1

GLOSSARY_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("streamer", "主播名"),
    ("nickname", "昵称/别名"),
    ("collab", "联动成员"),
    ("fan", "粉丝名"),
    ("meme", "专属梗词"),
    ("game", "游戏专名"),
    ("term", "通用术语"),
)
CATEGORY_LABELS: dict[str, str] = dict(GLOSSARY_CATEGORIES)
VALID_CATEGORIES = frozenset(CATEGORY_LABELS.keys())

_SHORT_KATAKANA_MAX = 3
_FOLD_MIN_LEN = 3
_KATAKANA_CH = re.compile(r"[ァ-ヺー]")
_HIRAGANA_CH = re.compile(r"[ぁ-ゖ]")
_KANA_CH = re.compile(r"[ぁ-ゖァ-ヺー]")
_HALF_KANA_RUN = re.compile(r"[ぁ-ゖァ-ヺ]?[｡-ﾟ゙゚]+")
_FOLD_AFTER = (
    "って", "さん", "ちゃん", "くん", "さま", "たち",
    "が", "は", "を", "に", "の", "と", "も", "へ", "や", "で",
)


def _new_id(prefix: str = "gl") -> str:
    return f"{prefix}_{secrets.token_hex(4)}"


def _is_latin_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def widen_kana(text: str) -> str:
    """Convert half-width katakana runs (and combining voicing marks) to full-width."""
    return _HALF_KANA_RUN.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text or "")


def _to_katakana(text: str) -> str:
    return "".join(chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in text)


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _ascii_lower(text: str) -> str:
    """Strictly length-preserving ASCII lowercase (avoids 1->N Unicode casefold shifts)."""
    return text.translate(_ASCII_LOWER)


def _find_verbatim_starts(text: str, form: str) -> list[int]:
    """Find whole-term occurrences, guarding short kana and Latin word boundaries."""
    starts: list[int] = []
    has_ascii_alpha = any(ch.isascii() and ch.isalpha() for ch in form)
    haystack = _ascii_lower(text) if has_ascii_alpha else text
    needle = _ascii_lower(form) if has_ascii_alpha else form
    edge_short_kata = (
        len(form) <= _SHORT_KATAKANA_MAX
        and all(_KATAKANA_CH.fullmatch(ch) for ch in form)
    )
    single_kana = len(form) == 1 and bool(_KANA_CH.fullmatch(form))
    i = haystack.find(needle)
    while i >= 0:
        j = i + len(needle)
        if j < len(text) and text[j] == "ー":
            j += 1
        kata_blocked = edge_short_kata and (
            (i > 0 and bool(_KATAKANA_CH.fullmatch(text[i - 1])))
            or (j < len(text) and bool(_KATAKANA_CH.fullmatch(text[j])))
        )
        single_kana_blocked = single_kana and (
            (i > 0 and bool(_KANA_CH.fullmatch(text[i - 1])))
            or (j < len(text) and bool(_KANA_CH.fullmatch(text[j])))
        )
        latin_blocked = (
            (_is_latin_alnum(form[0]) and i > 0 and _is_latin_alnum(text[i - 1]))
            or (_is_latin_alnum(form[-1]) and j < len(text) and _is_latin_alnum(text[j]))
        )
        if not kata_blocked and not single_kana_blocked and not latin_blocked:
            starts.append(i)
        i = haystack.find(needle, i + 1)
    return starts


def _all_starts(text: str, sub: str) -> list[int]:
    out: list[int] = []
    i = text.find(sub)
    while i >= 0:
        out.append(i)
        i = text.find(sub, i + 1)
    return out


def _forms_by_length(forms: Iterable[str]) -> tuple[str, ...]:
    cleaned = {str(f).strip() for f in forms if str(f).strip()}
    return tuple(sorted(cleaned, key=lambda s: (-len(s), s)))


@dataclass
class GlossaryEntry:
    source: str
    target: str
    category: str = "term"
    aliases: list[str] = field(default_factory=list)
    note: str = ""

    def all_forms(self) -> list[str]:
        forms: list[str] = []
        s = (self.source or "").strip()
        if s:
            forms.append(s)
        for a in self.aliases or []:
            aa = str(a).strip()
            if aa and aa not in forms:
                forms.append(aa)
        return forms

    def to_dict(self) -> dict[str, Any]:
        cat = self.category if self.category in VALID_CATEGORIES else "term"
        return {
            "source": str(self.source or "").strip(),
            "target": str(self.target or "").strip(),
            "category": cat,
            "aliases": [str(a).strip() for a in (self.aliases or []) if str(a).strip()],
            "note": str(self.note or "").strip(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GlossaryEntry":
        raw_aliases = data.get("aliases") or []
        if isinstance(raw_aliases, str):
            aliases = [p.strip() for p in re.split(r"[,，;/；]+", raw_aliases) if p.strip()]
        else:
            aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
        cat = str(data.get("category") or "term").strip().lower()
        if cat not in VALID_CATEGORIES:
            cat = "term"
        return cls(
            source=str(data.get("source") or "").strip(),
            target=str(data.get("target") or "").strip(),
            category=cat,
            aliases=aliases,
            note=str(data.get("note") or "").strip(),
        )


@dataclass
class Glossary:
    id: str = field(default_factory=lambda: _new_id("gl"))
    name: str = "未命名术语表"
    streamer: str = ""
    enabled: bool = True
    notes: str = ""
    entries: list[GlossaryEntry] = field(default_factory=list)
    updated_at: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": GLOSSARY_SCHEMA_VERSION,
            "id": str(self.id or _new_id("gl")),
            "name": str(self.name or "未命名术语表").strip(),
            "streamer": str(self.streamer or "").strip(),
            "enabled": bool(self.enabled),
            "notes": str(self.notes or "").strip(),
            "updated_at": int(self.updated_at),
            "entries": [e.to_dict() for e in self.entries if e.source.strip() and e.target.strip()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Glossary":
        raw_entries = data.get("entries") or []
        entries: list[GlossaryEntry] = []
        for item in raw_entries:
            if isinstance(item, dict):
                e = GlossaryEntry.from_dict(item)
                if e.source and e.target:
                    entries.append(e)
        return cls(
            id=str(data.get("id") or _new_id("gl")).strip(),
            name=str(data.get("name") or "未命名术语表").strip(),
            streamer=str(data.get("streamer") or "").strip(),
            enabled=True if data.get("enabled") is None else bool(data.get("enabled")),
            notes=str(data.get("notes") or "").strip(),
            entries=entries,
            updated_at=int(data.get("updated_at") or int(time.time())),
        )


def match_glossary_for_texts(
    glossary: Glossary | None,
    texts: Sequence[str],
    *,
    max_terms: int = 24,
) -> list[GlossaryEntry]:
    """Return ONLY glossary entries matched inside `texts`.

    Strategy:
    - Half-width katakana widened to full-width first.
    - All source forms & aliases sorted longest-first; longer matches mask sub-spans
      so short sub-forms (e.g. `リン` inside `リンネア`) do not fire erroneously.
    - Short katakana (`<= 3`) and Latin words enforce boundary guards.
    - Katakana forms (`>= 3`) also match hiragana spellings at safe kana/particle boundaries.
    """
    if glossary is None or not glossary.enabled or not glossary.entries or not texts:
        return []

    form_to_entries: dict[str, list[GlossaryEntry]] = {}
    for entry in glossary.entries:
        if not entry.source.strip() or not entry.target.strip():
            continue
        for raw_form in entry.all_forms():
            norm_form = widen_kana(raw_form)
            if len(norm_form) < 2:
                # Allow single-kanji/CJK explicit exact names only if not ASCII
                if not norm_form or norm_form.isascii():
                    continue
            form_to_entries.setdefault(norm_form, []).append(entry)

    if not form_to_entries:
        return []

    sorted_forms = _forms_by_length(form_to_entries.keys())
    kata_forms = [
        f for f in sorted_forms
        if len(f) >= _FOLD_MIN_LEN and all(_KATAKANA_CH.fullmatch(ch) for ch in f)
    ]

    matched_forms: set[str] = set()
    for raw_text in texts:
        norm = widen_kana(raw_text or "")
        if not norm:
            continue

        # 1. Longest-first verbatim matching with span masking (length-preserving ASCII lowercase)
        masked = norm
        for form in sorted_forms:
            has_ascii_alpha = any(ch.isascii() and ch.isalpha() for ch in form)
            if (_ascii_lower(form) not in _ascii_lower(masked)) if has_ascii_alpha else (form not in masked):
                continue
            starts = _find_verbatim_starts(masked, form)
            if not starts:
                continue
            matched_forms.add(form)
            for i in reversed(starts):
                masked = masked[:i] + ("\0" * len(form)) + masked[i + len(form):]

        # 2. Safe hiragana -> katakana folding for longer katakana terms
        if kata_forms and _HIRAGANA_CH.search(masked):
            kata_text = _to_katakana(masked)
            longer_spans = [
                (i, i + len(name))
                for name in sorted_forms
                if len(name) > _FOLD_MIN_LEN
                for i in _all_starts(kata_text, _to_katakana(name))
            ]
            for form in kata_forms:
                if form in matched_forms:
                    continue
                for i in _all_starts(kata_text, form):
                    j = i + len(form)
                    seg = masked[i:j]
                    if "\0" in seg or not _HIRAGANA_CH.search(seg):
                        continue
                    left_ok = (i == 0) or not bool(_KANA_CH.fullmatch(masked[i - 1]))
                    right_ok = (
                        (j == len(masked))
                        or not bool(_KANA_CH.fullmatch(masked[j]))
                        or (bool(_HIRAGANA_CH.fullmatch(masked[j])) and masked.startswith(_FOLD_AFTER, j))
                    )
                    inside_longer = any(a <= i and j <= b and (b - a) > (j - i) for a, b in longer_spans)
                    if left_ok and right_ok and not inside_longer:
                        matched_forms.add(form)
                        break

    seen_ids: set[int] = set()
    result: list[GlossaryEntry] = []
    for form in sorted_forms:
        if form not in matched_forms:
            continue
        for entry in form_to_entries.get(form, []):
            key = id(entry)
            if key in seen_ids:
                continue
            seen_ids.add(key)
            result.append(entry)
            if len(result) >= max_terms:
                return result
    return result


def format_glossary_prompt(matched: Sequence[GlossaryEntry]) -> str:
    """Format matched glossary entries concisely for prompt injection."""
    if not matched:
        return ""
    lines = ["术语表（请严格使用指定译名）："]
    for entry in matched:
        src = entry.source.strip()
        if entry.aliases:
            src = f"{src}（别名：{'/'.join(entry.aliases[:4])}）"
        line = f"- {src} → {entry.target.strip()}"
        if entry.note:
            line += f"（{entry.note.strip()}）"
        lines.append(line)
    return "\n".join(lines)


class GlossaryStore:
    """Atomic JSON store managing multiple independent streamer glossaries."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._glossaries: list[Glossary] = []
        self.reload()

    def reload(self) -> list[Glossary]:
        if not self.path.is_file():
            self._glossaries = []
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._glossaries = []
            return []
        items = raw.get("glossaries") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        parsed: list[Glossary] = []
        for item in items or []:
            if isinstance(item, dict):
                parsed.append(Glossary.from_dict(item))
        self._glossaries = parsed
        return list(self._glossaries)

    def save(self) -> Path:
        payload = {
            "schema_version": GLOSSARY_SCHEMA_VERSION,
            "glossaries": [g.to_dict() for g in self._glossaries],
        }
        return atomic_write_text(
            self.path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            allow_empty=False,
        )

    def list_glossaries(self, *, enabled_only: bool = False) -> list[Glossary]:
        if enabled_only:
            return [g for g in self._glossaries if g.enabled]
        return list(self._glossaries)

    def get(self, glossary_id: str) -> Glossary | None:
        gid = (glossary_id or "").strip()
        if not gid:
            return None
        for g in self._glossaries:
            if g.id == gid:
                return g
        return None

    def upsert(self, glossary: Glossary, autosave: bool = True) -> Glossary:
        glossary.updated_at = int(time.time())
        for idx, existing in enumerate(self._glossaries):
            if existing.id == glossary.id:
                self._glossaries[idx] = glossary
                break
        else:
            self._glossaries.append(glossary)
        if autosave:
            self.save()
        return glossary

    def delete(self, glossary_id: str, autosave: bool = True) -> bool:
        gid = (glossary_id or "").strip()
        before = len(self._glossaries)
        self._glossaries = [g for g in self._glossaries if g.id != gid]
        changed = len(self._glossaries) != before
        if changed and autosave:
            self.save()
        return changed

    def set_enabled(self, glossary_id: str, enabled: bool, autosave: bool = True) -> bool:
        g = self.get(glossary_id)
        if g is None:
            return False
        g.enabled = bool(enabled)
        g.updated_at = int(time.time())
        if autosave:
            self.save()
        return True

    def export_glossary_json(self, glossary_id: str, dest_path: str | Path) -> Path:
        g = self.get(glossary_id)
        if g is None:
            raise KeyError(f"术语表不存在：{glossary_id}")
        text = json.dumps(g.to_dict(), ensure_ascii=False, indent=2) + "\n"
        return atomic_write_text(dest_path, text, encoding="utf-8", allow_empty=False)

    def import_glossary_json(self, src_path: str | Path, *, autosave: bool = True) -> Glossary:
        p = Path(src_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("术语表 JSON 格式无效（顶层应为对象）")
        if "entries" not in data or not isinstance(data.get("entries"), list):
            raise ValueError("术语表 JSON 缺少 entries 列表")
        g = Glossary.from_dict(data)
        if self.get(g.id) is not None:
            g.id = _new_id("gl")
        return self.upsert(g, autosave=autosave)
