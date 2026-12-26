"""Task ID generation, isolated output/download directories, and sanitized task.json metadata."""
from __future__ import annotations

import json
import re
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .file_ops import atomic_write_text

SCHEMA_VERSION = 1

_ALLOWED_METADATA_KEYS = (
    "schema_version",
    "task_id",
    "source",
    "title",
    "media_mode",
    "is_audio",
    "language",
    "asr_model",
    "output_mode",
    "status",
    "created_at",
    "updated_at",
    "cue_count",
    "failed_translations",
    "outputs",
    "error_stage",
    "error_code",
    "error",
)

_URL_RE = re.compile(r"https?://[^\s<>'\"`]+", re.IGNORECASE)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|signature|sig|secret|access[_-]?token|authorization)\s*([:=])\s*[^\s&;,\"']+"
)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(\d{3})\b", re.IGNORECASE)


def generate_task_id() -> str:
    """Return an 8-character lowercase hexadecimal task ID."""
    return secrets.token_hex(4)


def safe_stem(name: str) -> str:
    """Sanitize a filename stem for safe Windows directory and file names."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "").strip())
    cleaned = cleaned.strip(". ")
    return cleaned[:60] or "video"


def validate_url_input(url: str) -> None:
    """Strictly validate an HTTP(S) URL (scheme, hostname, brackets, numeric port 1..65535)."""
    src = (url or "").strip()
    try:
        parts = urlsplit(src)
        port = parts.port
    except ValueError as exc:
        raise ValueError("无效的媒体链接格式（请检查网址、端口或括号）") from exc
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError("无效的媒体链接格式（请检查网址、端口或括号）")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("无效的媒体链接格式（请检查网址、端口或括号）")


def sanitize_source_for_metadata(source: str) -> str:
    """Strip credentials, query parameters, and fragments from URLs; keep basename for local files."""
    src = (source or "").strip()
    if not src:
        return ""
    low = src.lower()
    if low.startswith("http://") or low.startswith("https://"):
        try:
            parts = urlsplit(src)
            host = parts.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = parts.port
            netloc = f"{host}:{port}" if port is not None else host
            return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
        except ValueError:
            return "[invalid-url]"
    return Path(src).name


def sanitize_text_for_display(text: str) -> str:
    """Redact URL query/userinfo/fragments and common secret markers from text."""
    s = str(text or "").strip()
    if not s:
        return ""

    def _scrub_url(m: re.Match[str]) -> str:
        return sanitize_source_for_metadata(m.group(0))

    s = _URL_RE.sub(_scrub_url, s)
    s = _BEARER_RE.sub("Bearer [REDACTED]", s)
    s = _SK_KEY_RE.sub("[REDACTED]", s)
    s = _SECRET_KV_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", s)
    return s[:300]


def classify_task_error(stage: str, exc: Exception) -> dict[str, str]:
    """Map an arbitrary exception to a strictly controlled (stage, code, message) dict.

    Never returns raw exception messages, URLs, query parameters, or provider response bodies.
    """
    st = (stage or "init").strip().lower()
    if isinstance(exc, ValueError) and st in ("init", "acquire"):
        return {
            "stage": "acquire",
            "code": "INVALID_URL",
            "message": "无效的媒体链接格式（请检查网址、端口或括号）",
        }

    raw = str(exc or "")
    http_m = _HTTP_STATUS_RE.search(raw)
    if http_m and st == "translate":
        code_num = int(http_m.group(1))
        known = {
            401: "翻译服务认证失败（HTTP 401），请检查 API Key",
            402: "翻译服务余额不足（HTTP 402）",
            403: "翻译服务拒绝访问（HTTP 403），请检查权限或账号状态",
            404: "翻译接口或模型不存在（HTTP 404），请检查配置",
            429: "翻译服务请求过于频繁（HTTP 429），请稍后重试",
        }
        msg = known.get(code_num, f"翻译服务返回错误（HTTP {code_num}）")
        return {"stage": "translate", "code": f"TRANSLATE_HTTP_{code_num}", "message": msg}

    if "请先粘贴音视频链接" in raw:
        return {"stage": "init", "code": "EMPTY_SOURCE", "message": "请先粘贴音视频链接或选择本地媒体文件"}
    if "找不到本地文件" in raw:
        return {"stage": "acquire", "code": "LOCAL_FILE_NOT_FOUND", "message": "找不到指定的本地媒体文件"}
    if "未找到 ffmpeg" in raw.lower():
        return {"stage": st, "code": "FFMPEG_MISSING", "message": "未找到 ffmpeg，请在「设置」页配置路径"}
    if "未找到 yt-dlp" in raw.lower():
        return {"stage": "acquire", "code": "YTDLP_MISSING", "message": "未找到 yt-dlp，请在「设置」页配置路径"}
    if "未识别出任何语音字幕" in raw:
        return {"stage": "asr", "code": "ASR_EMPTY", "message": "未识别出任何语音字幕，请检查音轨或更换识别模型"}
    if "未找到可用的翻译模型供应商" in raw:
        return {"stage": "translate", "code": "PROVIDER_MISSING", "message": "未找到可用的翻译模型供应商，请在「模型」页配置"}
    if "llama-server" in raw.lower() or "galtransl" in raw.lower():
        return {"stage": "translate", "code": "LLAMA_START_FAILED", "message": "本地 GalTransl 服务启动失败，请检查模型与运行库路径"}

    if st == "acquire":
        return {"stage": "acquire", "code": "DOWNLOAD_FAILED", "message": "获取媒体失败，请检查链接有效性或网络状态"}
    if st == "asr":
        return {"stage": "asr", "code": "ASR_FAILED", "message": "语音识别失败，请检查音轨或识别模型设置"}
    if st == "translate":
        return {"stage": "translate", "code": "TRANSLATE_FAILED", "message": "字幕翻译失败，已保留已生成的原文字幕"}
    if st == "export":
        return {"stage": "export", "code": "EXPORT_FAILED", "message": "字幕结果保存失败，请检查输出目录权限"}
    return {"stage": st, "code": "UNEXPECTED_ERROR", "message": "任务执行失败，请检查输入与配置后重试"}


def create_task_output_dir(
    output_root: Path,
    stem: str,
    task_id: str | None = None,
) -> tuple[str, Path]:
    """Create an isolated output directory `<root>/<stem>_<YYYYMMDD_HHMMSS>_<task_id>/`."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    cleaned_stem = safe_stem(stem)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    tid = (task_id or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{8,}", tid):
        tid = generate_task_id()

    for _ in range(32):
        cand = root / f"{cleaned_stem}_{stamp}_{tid}"
        try:
            cand.mkdir(parents=False, exist_ok=False)
            return tid, cand
        except FileExistsError:
            tid = generate_task_id()
    raise RuntimeError(f"无法在目录中创建唯一任务文件夹：{root}")


def create_task_download_dir(
    cache_root: Path,
    task_id: str | None = None,
) -> tuple[str, Path]:
    """Create an isolated empty download directory `<cache_root>/downloads/<task_id>/`."""
    dl_root = Path(cache_root) / "downloads"
    dl_root.mkdir(parents=True, exist_ok=True)
    tid = (task_id or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{8,}", tid):
        tid = generate_task_id()

    for _ in range(32):
        cand = dl_root / tid
        try:
            cand.mkdir(parents=False, exist_ok=False)
            return tid, cand
        except FileExistsError:
            tid = generate_task_id()
    raise RuntimeError(f"无法创建唯一下载缓存目录：{dl_root}")


def write_task_metadata(task_dir: Path, data: dict[str, Any]) -> Path:
    """Persist strictly whitelisted, secret-free metadata to `<task_dir>/task.json`."""
    filtered: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
    for key in _ALLOWED_METADATA_KEYS:
        if key in data and key != "schema_version":
            filtered[key] = data[key]
    if "source" in filtered and isinstance(filtered["source"], str):
        filtered["source"] = sanitize_source_for_metadata(filtered["source"])
    if "error" in filtered and isinstance(filtered["error"], str):
        filtered["error"] = sanitize_text_for_display(filtered["error"])
    filtered["updated_at"] = int(time.time())
    payload = json.dumps(filtered, ensure_ascii=False, indent=2) + "\n"
    return atomic_write_text(Path(task_dir) / "task.json", payload, encoding="utf-8")
