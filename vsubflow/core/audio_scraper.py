"""Pure-audio detection, webpage audio sniffing, and direct/HLS audio downloading."""
from __future__ import annotations

import html as html_lib
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urljoin, urlparse

import httpx

from .config import safe_env
from .task_store import sanitize_source_for_metadata

AUDIO_EXTS: tuple[str, ...] = (".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".opus", ".wma")
_SNIFF_EXTS: tuple[str, ...] = AUDIO_EXTS + (".m3u8",)

_DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

_CONTENT_TYPE_EXT: dict[str, str] = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/x-ms-wma": ".wma",
    "application/vnd.apple.mpegurl": ".m3u8",
    "application/x-mpegurl": ".m3u8",
    "audio/mpegurl": ".m3u8",
}

_EXT_PATTERN = "|".join(ext.lstrip(".") for ext in _SNIFF_EXTS)
# Matches absolute URLs (including JS-escaped \/, \u002F, \u003A) ending in audio/m3u8 extension (+ optional query)
_ABS_URL_RE = re.compile(
    rf"""https?(?::|\\u003[aA])(?:\\?/|\\u002[fF]){{2}}[^\s"'`<>)\]]*?\.(?:{_EXT_PATTERN})(?![a-zA-Z0-9_])(?:(?:\?|\\u003[fF])[^\s"'`<>)\],]*)?""",
    re.IGNORECASE,
)
# Matches protocol-relative or quoted relative paths like "/media/ep01.mp3?token=abc"
_REL_URL_RE = re.compile(
    rf"""["'`]((?://|/)?[^"'`\s<>]+\.(?:{_EXT_PATTERN})(?![a-zA-Z0-9_])(?:\?[^"'`\s<>]*)?)["'`]""",
    re.IGNORECASE,
)

_CREATE_FLAGS = (0x08000000 | 0x00000200) if os.name == "nt" else 0
_FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


def is_audio_file(path: str | Path) -> bool:
    """Return True if path's extension is a known pure-audio format."""
    raw = str(path or "").strip()
    if not raw:
        return False
    # Strip URL query/fragment if a URL is passed
    if "://" in raw:
        raw = urlparse(raw).path
    return Path(raw).suffix.lower() in AUDIO_EXTS


@dataclass
class WebAudioItem:
    url: str
    title: str
    ext: str
    source_type: str
    headers: dict[str, str] = field(default_factory=dict)


def _unescape_js_url(raw: str) -> str:
    """Unescape HTML entities and JS-escaped slashes/colons/ampersands."""
    s = html_lib.unescape((raw or "").strip())
    s = s.replace(r"\/", "/")
    s = re.sub(r"\\u002[fF]", "/", s)
    s = re.sub(r"\\u0026", "&", s)
    s = re.sub(r"\\u003[aA]", ":", s)
    s = re.sub(r"\\u003[dD]", "=", s)
    s = re.sub(r"\\u003[fF]", "?", s)
    return s.strip().strip("\"'`").rstrip(";,")


def _url_ext_and_stem(url: str) -> tuple[str, str]:
    """Extract clean lowercase extension and unquoted filename stem (stripping ?query/#fragment)."""
    parsed = urlparse(url)
    path = unquote(parsed.path or "")
    p = Path(path)
    ext = p.suffix.lower()
    stem = p.stem.strip()
    return ext, stem


def _safe_filename(name: str, fallback: str = "web_audio") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "").strip())
    cleaned = cleaned.strip(". ")
    return cleaned[:80] or fallback


def _default_headers(page_url: str) -> dict[str, str]:
    parsed = urlparse(page_url)
    origin = f"{parsed.scheme}://{parsed.netloc}/" if parsed.scheme and parsed.netloc else page_url
    return {
        "User-Agent": _DEFAULT_UA,
        "Referer": page_url if page_url.startswith(("http://", "https://")) else origin,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8,ja;q=0.7",
    }


class _AudioHTMLParser(HTMLParser):
    """Lightweight HTML parser harvesting title, audio/source/meta/link/anchor tags, and JSON-LD."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_title = False
        self.title_parts: list[str] = []
        self.og_title = ""
        self.in_audio = 0
        self.in_jsonld = False
        self.jsonld_buf: list[str] = []
        self.jsonld_blocks: list[str] = []
        # list of (raw_url, source_type, hint_title, hint_mime)
        self.candidates: list[tuple[str, str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        amap = {k.lower(): (v or "").strip() for k, v in attrs if k}

        if t == "title":
            self.in_title = True
        elif t == "audio":
            self.in_audio += 1
            for attr in ("src", "data-src", "data-audio", "data-url"):
                val = amap.get(attr, "")
                if val:
                    self.candidates.append((val, "html-audio", amap.get("title", ""), amap.get("type", "")))
        elif t == "source":
            src = amap.get("src") or amap.get("data-src") or ""
            mime = amap.get("type", "").lower()
            if src:
                ext, _ = _url_ext_and_stem(src)
                if self.in_audio > 0 or mime.startswith("audio/") or "mpegurl" in mime or ext in _SNIFF_EXTS:
                    self.candidates.append((src, "html-source", amap.get("title", ""), mime))
        elif t == "meta":
            prop = (amap.get("property") or amap.get("name") or "").lower()
            content = amap.get("content", "")
            if prop in ("og:title", "twitter:title") and content and not self.og_title:
                self.og_title = content
            elif prop in ("og:audio", "og:audio:url", "og:audio:secure_url", "twitter:player:stream") and content:
                self.candidates.append((content, "meta-og-audio", "", ""))
        elif t == "link":
            href = amap.get("href", "")
            rel = amap.get("rel", "").lower()
            mime = amap.get("type", "").lower()
            if href:
                ext, _ = _url_ext_and_stem(href)
                if "enclosure" in rel or mime.startswith("audio/") or "mpegurl" in mime or ext in _SNIFF_EXTS:
                    self.candidates.append((href, "html-link", amap.get("title", ""), mime))
        elif t == "a":
            href = amap.get("href", "")
            if href:
                ext, _ = _url_ext_and_stem(href)
                if ext in _SNIFF_EXTS:
                    self.candidates.append((href, "html-link", amap.get("title", ""), ""))
        elif t == "script":
            stype = amap.get("type", "").lower()
            if "ld+json" in stype:
                self.in_jsonld = True
                self.jsonld_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self.in_title = False
        elif t == "audio":
            self.in_audio = max(0, self.in_audio - 1)
        elif t == "script" and self.in_jsonld:
            self.in_jsonld = False
            block = "".join(self.jsonld_buf).strip()
            if block:
                self.jsonld_blocks.append(block)
            self.jsonld_buf = []

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)
        elif self.in_jsonld:
            self.jsonld_buf.append(data)

    @property
    def page_title(self) -> str:
        t = re.sub(r"\s+", " ", "".join(self.title_parts)).strip()
        return t or self.og_title


def _walk_jsonld(node: Any, out: list[tuple[str, str, str, str]], fallback_title: str = "") -> None:
    if isinstance(node, list):
        for item in node:
            _walk_jsonld(item, out, fallback_title)
        return
    if not isinstance(node, dict):
        return

    node_title = str(node.get("name") or node.get("headline") or fallback_title or "").strip()
    node_type = str(node.get("@type") or "").lower()
    is_audio_node = any(k in node_type for k in ("audio", "podcast", "music", "episode", "radio"))

    # Direct "audio" field (string or nested object/list)
    audio_val = node.get("audio")
    if isinstance(audio_val, str) and audio_val.strip():
        out.append((audio_val.strip(), "json-ld", node_title, ""))
    elif isinstance(audio_val, (dict, list)):
        _walk_jsonld(audio_val, out, node_title)

    # contentUrl / associatedMedia / encoding
    for key in ("contentUrl", "embedUrl"):
        val = node.get(key)
        if isinstance(val, str) and val.strip():
            ext, _ = _url_ext_and_stem(val)
            if is_audio_node or ext in _SNIFF_EXTS:
                out.append((val.strip(), "json-ld", node_title, ""))

    for k, v in node.items():
        if k in ("audio", "contentUrl", "embedUrl"):
            continue
        if isinstance(v, (dict, list)):
            _walk_jsonld(v, out, node_title)


def extract_audio_items_from_html(
    html: str,
    page_url: str,
    headers: dict[str, str] | None = None,
) -> list[WebAudioItem]:
    """Parse HTML text and return deduplicated WebAudioItem candidates."""
    req_headers = dict(headers) if headers else _default_headers(page_url)
    parser = _AudioHTMLParser()
    try:
        parser.feed(html or "")
        parser.close()
    except Exception:
        pass

    page_title = parser.page_title
    raw_candidates: list[tuple[str, str, str, str]] = list(parser.candidates)

    # Parse JSON-LD blocks
    for block in parser.jsonld_blocks:
        try:
            data = json.loads(block)
            _walk_jsonld(data, raw_candidates, page_title)
        except Exception:
            continue

    # Regex scan over raw HTML + inline scripts (including escaped \/)
    if html:
        for m in _ABS_URL_RE.finditer(html):
            raw_candidates.append((m.group(0), "regex-scan", "", ""))
        for m in _REL_URL_RE.finditer(html):
            raw_candidates.append((m.group(1), "regex-scan", "", ""))

    items: list[WebAudioItem] = []
    seen: set[str] = set()

    for raw_url, src_type, hint_title, hint_mime in raw_candidates:
        cleaned = _unescape_js_url(raw_url)
        if not cleaned or cleaned.startswith(("data:", "javascript:", "blob:", "mailto:", "#")):
            continue
        full_url = urljoin(page_url, cleaned)
        parsed = urlparse(full_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            continue
        if full_url in seen:
            continue
        seen.add(full_url)

        ext, stem = _url_ext_and_stem(full_url)
        if ext not in _SNIFF_EXTS:
            mime_key = (hint_mime or "").split(";")[0].strip().lower()
            ext = _CONTENT_TYPE_EXT.get(mime_key, ".mp3")

        eff_type = "hls" if ext == ".m3u8" else src_type
        title = hint_title or page_title or stem or parsed.netloc
        # Distinguish multiple tracks with distinct filenames when title is just page_title
        if not hint_title and page_title and stem and stem.lower() not in page_title.lower():
            title = f"{page_title} - {stem}"

        items.append(
            WebAudioItem(
                url=full_url,
                title=title.strip(),
                ext=ext,
                source_type=eff_type,
                headers=dict(req_headers),
            )
        )

    return items


def sniff_web_audio(page_url: str, timeout: float = 15.0) -> list[WebAudioItem]:
    """Sniff direct audio URLs or embedded audio streams from a webpage."""
    url = (page_url or "").strip()
    if not url:
        return []
    if not url.lower().startswith(("http://", "https://")):
        return []

    headers = _default_headers(url)

    # (a) Direct audio or HLS URL check before fetching full body
    ext, stem = _url_ext_and_stem(url)
    if ext in _SNIFF_EXTS:
        return [
            WebAudioItem(
                url=url,
                title=stem or urlparse(url).netloc or "audio",
                ext=ext,
                source_type="hls" if ext == ".m3u8" else "direct",
                headers=headers,
            )
        ]

    # (b) Fetch page with streaming so extensionless audio redirects don't blow memory
    max_html_bytes = 3 * 1024 * 1024
    with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            final_url = str(resp.url)
            ct = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()

            # Server returned an audio stream or HLS playlist directly
            if ct.startswith("audio/") or ct in ("application/vnd.apple.mpegurl", "application/x-mpegurl"):
                det_ext, det_stem = _url_ext_and_stem(final_url)
                if det_ext not in _SNIFF_EXTS:
                    det_ext = _CONTENT_TYPE_EXT.get(ct, ".mp3")
                return [
                    WebAudioItem(
                        url=final_url,
                        title=det_stem or urlparse(final_url).netloc or "audio",
                        ext=det_ext,
                        source_type="hls" if det_ext == ".m3u8" else "direct",
                        headers=_default_headers(final_url),
                    )
                ]

            chunks: list[bytes] = []
            read_total = 0
            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                chunks.append(chunk)
                read_total += len(chunk)
                if read_total >= max_html_bytes:
                    break
            raw_bytes = b"".join(chunks)
            encoding = resp.encoding or "utf-8"
            try:
                html_text = raw_bytes.decode(encoding, errors="replace")
            except LookupError:
                html_text = raw_bytes.decode("utf-8", errors="replace")

    return extract_audio_items_from_html(html_text, final_url, headers=_default_headers(final_url))


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=0x08000000,
                timeout=5,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _download_hls_audio(
    item: WebAudioItem,
    out_path: Path,
    ffmpeg_path: str,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    if not ffmpeg_path or not Path(ffmpeg_path).is_file():
        raise RuntimeError("下载 m3u8 音频流需要 ffmpeg，请在「设置」页配置路径")

    cmd = [ffmpeg_path, "-y", "-hide_banner"]
    if item.headers:
        hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in item.headers.items() if v)
        if hdr_lines:
            cmd.extend(["-headers", hdr_lines])
    cmd.extend([
        "-i", item.url,
        "-vn",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_path),
    ])

    if on_log:
        on_log(f"使用 FFmpeg 下载 HLS 音频流：{sanitize_source_for_metadata(item.url)}")
    if on_progress:
        on_progress(0.05, "正在拉取 HLS 音频流…")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=safe_env(),
        creationflags=_CREATE_FLAGS,
    )
    tail = ""
    try:
        assert proc.stdout is not None
        buf = b""
        read_fn = getattr(proc.stdout, "read1", None) or proc.stdout.read
        while True:
            if cancel_event and cancel_event.is_set():
                _kill_proc(proc)
                raise InterruptedError("下载已取消")
            chunk = read_fn(512)
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]+", buf)
            buf = parts.pop() if parts else b""
            for raw in parts:
                try:
                    line = raw.decode("utf-8").strip()
                except UnicodeDecodeError:
                    line = raw.decode("gb18030", errors="replace").strip()
                if not line:
                    continue
                tail = (tail + "\n" + line)[-1500:]
                tm = _FFMPEG_TIME_RE.search(line)
                if tm and on_progress:
                    sec = int(tm.group(1)) * 3600 + int(tm.group(2)) * 60 + float(tm.group(3))
                    # Indeterminate smooth progress toward 0.92
                    frac = min(0.92, 0.1 + (sec / (sec + 120.0)) * 0.82)
                    on_progress(frac, f"拉取 HLS 音频 {int(sec)}s…")
        proc.wait()
    except InterruptedError:
        if out_path.is_file():
            try:
                out_path.unlink()
            except Exception:
                pass
        raise
    finally:
        if proc.poll() is None:
            _kill_proc(proc)
            try:
                proc.wait(timeout=3)
            except Exception:
                pass
        for pipe in (proc.stdout, proc.stderr, proc.stdin):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg 下载 HLS 音频失败：{tail[-300:]}")
    if on_progress:
        on_progress(1.0, "HLS 音频下载完成")
    return out_path


def download_direct_audio(
    item: WebAudioItem,
    out_dir: Path,
    ffmpeg_path: str = "",
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Download a direct audio URL via httpx or remux an HLS .m3u8 stream via ffmpeg."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    url_ext, url_stem = _url_ext_and_stem(item.url)
    ext = (item.ext or url_ext or ".mp3").lower()
    if not ext.startswith("."):
        ext = "." + ext

    stem = _safe_filename(item.title or url_stem or "web_audio")

    if ext == ".m3u8" or item.source_type == "hls" or url_ext == ".m3u8":
        target = out_dir / f"{stem}.m4a"
        return _download_hls_audio(
            item,
            out_path=target,
            ffmpeg_path=ffmpeg_path,
            cancel_event=cancel_event,
            on_log=on_log,
            on_progress=on_progress,
        )

    if ext not in AUDIO_EXTS:
        ext = ".mp3"

    headers = dict(item.headers) if item.headers else _default_headers(item.url)
    if on_log:
        on_log(f"直接下载音频：{sanitize_source_for_metadata(item.url)}")

    part_path: Path | None = None
    try:
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(20.0, read=60.0), headers=headers) as client:
            with client.stream("GET", item.url) as resp:
                resp.raise_for_status()
                ct = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ext == ".mp3" and ct in _CONTENT_TYPE_EXT and _CONTENT_TYPE_EXT[ct] in AUDIO_EXTS:
                    ext = _CONTENT_TYPE_EXT[ct]
                final_path = out_dir / f"{stem}{ext}"
                part_path = out_dir / f"{stem}{ext}.part"

                total = 0
                try:
                    total = int(resp.headers.get("content-length") or 0)
                except ValueError:
                    total = 0

                downloaded = 0
                with part_path.open("wb") as fp:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("下载已取消")
                        if not chunk:
                            continue
                        fp.write(chunk)
                        downloaded += len(chunk)
                        if on_progress:
                            if total > 0:
                                frac = min(1.0, downloaded / total)
                                on_progress(frac, f"下载音频 {frac * 100:.0f}%")
                            else:
                                mb = downloaded / (1024 * 1024)
                                frac = min(0.92, mb / (mb + 5.0))
                                on_progress(frac, f"已下载 {mb:.1f} MB")

                if downloaded == 0:
                    raise RuntimeError("音频下载结果为空")

        if final_path.is_file():
            final_path.unlink()
        part_path.replace(final_path)
        if on_progress:
            on_progress(1.0, "音频下载完成")
        return final_path
    except Exception:
        if part_path and part_path.is_file():
            try:
                part_path.unlink()
            except Exception:
                pass
        raise
