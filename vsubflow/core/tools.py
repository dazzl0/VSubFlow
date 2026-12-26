"""Auto-discovery of local binaries, translation models, and Whisper caches."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from .audio_scraper import AUDIO_EXTS
from .config import DATA_DIR

_WEIGHT_SUFFIXES = (".bin", ".safetensors", ".onnx", ".gguf")
_WEIGHT_MIN_BYTES = 1024 * 1024  # 1 MB
_VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi")
_MEDIA_EXTS = _VIDEO_EXTS + AUDIO_EXTS
_CUDA_DLL_HANDLES: list[Any] = []
_CUDA_REGISTERED = False


def _load_local_paths() -> dict[str, Any]:
    """Read optional gitignored `data/local_paths.json` for machine-local extra search dirs."""
    path = DATA_DIR / "local_paths.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _split_env_dirs(var_name: str) -> list[Path]:
    raw = (os.environ.get(var_name) or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.replace(";", os.pathsep).split(os.pathsep) if p.strip()]
    return [Path(p) for p in parts]


def _path_list_from_local(key: str) -> list[Path]:
    val = _load_local_paths().get(key)
    if not isinstance(val, list):
        return []
    return [Path(str(item).strip()) for item in val if str(item or "").strip()]


def find_cuda_lib_dirs() -> list[Path]:
    """Locate local directories containing CUDA 12 / cuDNN 9 DLLs."""
    cands: list[Path] = []
    cands.extend(_split_env_dirs("VSUBFLOW_CUDA_LIB"))
    cands.extend(_path_list_from_local("cuda_lib_dirs"))
    cands.append(DATA_DIR / "runtime" / "lib")

    # Probe nvidia-* wheels inside Python site-packages if installed
    for sp in sys.path:
        try:
            base = Path(sp)
            if not base.is_dir():
                continue
            for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
                p = base / sub
                if p.is_dir():
                    cands.append(p)
        except Exception:
            continue

    found: list[Path] = []
    seen: set[str] = set()
    for d in cands:
        key = str(d).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if d.is_dir() and ((d / "cublas64_12.dll").is_file() or (d / "cudnn64_9.dll").is_file()):
                found.append(d)
        except Exception:
            continue
    return found


def register_cuda_dll_dirs() -> list[str]:
    """Register discovered CUDA 12 / cuDNN 9 directories on Windows (idempotent)."""
    global _CUDA_REGISTERED
    if _CUDA_REGISTERED:
        return [str(d) for d in find_cuda_lib_dirs()]
    registered: list[str] = []
    dirs = find_cuda_lib_dirs()
    cur_path = os.environ.get("PATH", "")
    path_parts = [p.lower() for p in cur_path.split(os.pathsep) if p]
    for d in dirs:
        ds = str(d)
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(ds))
            except Exception:
                pass
        if ds.lower() not in path_parts:
            cur_path = ds + os.pathsep + cur_path
            path_parts.append(ds.lower())
        registered.append(ds)
    if registered:
        os.environ["PATH"] = cur_path
    _CUDA_REGISTERED = True
    return registered


def _first_existing_file(candidates: list[Path | str]) -> str:
    for item in candidates:
        if not item:
            continue
        p = Path(item)
        try:
            if p.is_file():
                return str(p)
        except Exception:
            continue
    return ""


def _user_override(cfg: dict[str, Any] | None, key: str) -> str:
    if not cfg:
        return ""
    v = str(cfg.get(key) or "").strip()
    return v if v and Path(v).is_file() else ""


def find_ffmpeg(cfg: dict[str, Any] | None = None) -> str:
    ov = _user_override(cfg, "ffmpeg_path")
    if ov:
        return ov
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    return _first_existing_file([
        home / ".local" / "bin" / "ffmpeg.exe",
        DATA_DIR / "bin" / "ffmpeg.exe",
        shutil.which("ffmpeg") or "",
    ])


def find_ytdlp(cfg: dict[str, Any] | None = None) -> str:
    ov = _user_override(cfg, "ytdlp_path")
    if ov:
        return ov
    exe_dir = Path(sys.executable).resolve().parent
    venv_ytdlp = exe_dir / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp")
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    return _first_existing_file([
        venv_ytdlp,
        home / ".local" / "bin" / "yt-dlp.exe",
        DATA_DIR / "bin" / "yt-dlp.exe",
        shutil.which("yt-dlp") or "",
    ])


def find_llama_server(cfg: dict[str, Any] | None = None) -> str:
    ov = _user_override(cfg, "llama_server_path")
    if ov:
        return ov
    return _first_existing_file([
        DATA_DIR / "llamacpp" / "bin" / "llama-server.exe",
        shutil.which("llama-server") or "",
    ])


def _find_gguf_in_dir(d: Path) -> str:
    if not d.is_dir():
        return ""
    preferred = [
        d / "galtransl" / "Galtransl-v4-4B-2601.gguf",
        d / "Galtransl-v4-4B-2601.gguf",
    ]
    for p in preferred:
        if p.is_file():
            return str(p)
    try:
        for p in sorted(d.rglob("*.gguf")):
            if p.is_file() and p.stat().st_size > _WEIGHT_MIN_BYTES:
                return str(p)
    except Exception:
        pass
    return ""


def find_galtransl_model(cfg: dict[str, Any] | None = None) -> str:
    ov = _user_override(cfg, "translate_model_path")
    if ov:
        return ov
    if cfg:
        raw = str(cfg.get("translate_model_path") or "").strip()
        if raw and Path(raw).is_dir():
            hit = _find_gguf_in_dir(Path(raw))
            if hit:
                return hit
    exact = DATA_DIR / "models" / "galtransl" / "Galtransl-v4-4B-2601.gguf"
    if exact.is_file():
        return str(exact)
    hit = _find_gguf_in_dir(DATA_DIR / "models")
    if hit:
        return hit
    return ""


def whisper_hub_candidates() -> list[Path]:
    """Ordered HuggingFace hub cache dirs containing faster-whisper snapshots."""
    out: list[Path] = []
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    out.append(home / ".cache" / "huggingface" / "hub")
    out.append(DATA_DIR / "models" / "huggingface" / "hub")
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in out:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def primary_whisper_hub() -> Path:
    """Preferred hub dir for downloading new Whisper models."""
    cands = whisper_hub_candidates()
    for p in cands:
        if p.is_dir():
            return p
    target = DATA_DIR / "models" / "huggingface" / "hub"
    target.mkdir(parents=True, exist_ok=True)
    return target


def is_complete_weight(path: Path) -> bool:
    name = path.name.lower()
    if not name.endswith(_WEIGHT_SUFFIXES) or name.endswith(".incomplete"):
        return False
    try:
        target = path.resolve(strict=True) if path.is_symlink() else path
        if not target.is_file() or target.name.lower().endswith(".incomplete"):
            return False
        return target.stat().st_size > _WEIGHT_MIN_BYTES
    except Exception:
        return False


def find_whisper_snapshot(repo_id: str) -> Path | None:
    """Return a valid local snapshot dir for an HF Whisper repo, or None."""
    short_name = repo_id.split("/")[-1]
    direct_candidates: list[Path] = []
    for base in _split_env_dirs("VSUBFLOW_MODELS_DIR"):
        direct_candidates.append(base / short_name)
    for base in _path_list_from_local("whisper_model_dirs"):
        direct_candidates.append(base / short_name)
    direct_candidates.append(DATA_DIR / "models" / short_name)

    for dc in direct_candidates:
        try:
            if dc.is_dir() and any(is_complete_weight(f) for f in dc.iterdir()):
                return dc
        except Exception:
            continue

    slug = "models--" + repo_id.replace("/", "--")
    for hub in whisper_hub_candidates():
        snaps = hub / slug / "snapshots"
        if not snaps.is_dir():
            continue
        try:
            for d in sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if not d.is_dir():
                    continue
                if any(is_complete_weight(f) for f in d.rglob("*")):
                    return d
        except Exception:
            continue
    return None


def find_demo_assets() -> tuple[str, str]:
    """Locate a local media + matching SRT pair inside `data/work` (and `data/output`)."""
    work_dir = DATA_DIR / "work"
    out_dir = DATA_DIR / "output"

    default_vid = work_dir / "clip60.mp4"
    default_srt = work_dir / "clip60.srt"
    if default_vid.is_file() and default_srt.is_file():
        return str(default_vid), str(default_srt)

    if not work_dir.is_dir():
        return "", ""

    try:
        media_files = sorted(
            (f for f in work_dir.iterdir() if f.is_file() and f.suffix.lower() in _MEDIA_EXTS),
            key=lambda f: f.name.lower(),
        )
    except Exception:
        return "", ""

    for media in media_files:
        stem = media.stem
        srt_candidates = [
            work_dir / f"{stem}.srt",
            out_dir / f"{stem}-bilingual.srt",
            out_dir / f"{stem}-zh.srt",
            out_dir / f"{stem}-raw.srt",
            out_dir / f"{stem}.srt",
        ]
        for srt in srt_candidates:
            if srt.is_file():
                return str(media), str(srt)
    return "", ""


def discover_all(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    return {
        "ffmpeg": find_ffmpeg(cfg),
        "ytdlp": find_ytdlp(cfg),
        "llama_server": find_llama_server(cfg),
        "galtransl_model": find_galtransl_model(cfg),
    }
