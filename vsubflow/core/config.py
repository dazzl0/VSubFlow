"""Configuration storage, defaults, and style presets."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = APP_ROOT / "data"
TMP_DIR = DATA_DIR / "_tmp"
DEFAULT_WORK_DIR = DATA_DIR / "work"
DEFAULT_OUTPUT_DIR = DATA_DIR / "output"
CONFIG_PATH = DATA_DIR / "config.json"

DEFAULT_OVERLAY_STYLE: dict[str, Any] = {
    "fontFamily": "Microsoft YaHei UI",
    "fontWeight": "bold",
    "fontSize": 30,
    "nextScale": 72,
    "color": "#FFFFFF",
    "nextColor": "#C8CDD6",
    "outlineColor": "#000000",
    "outlineWidth": 3,
    "shadow": 2,
    "nextPos": "bottom",      # bottom | top | left | right
    "align": "center",        # center | left | right
    "lineGap": 8,
    "width": 1040,
    "radius": 14,
    "bgColor": "#090A0D",
    "bgAlpha": 72,            # 0..100
    "bgTransparent": False,
    "showAccent": True,
    "accentColor": "#E85D2A",
    "showCur": True,
    "showNext": True,
    "showLock": True,
    "hideEmpty": False,
    "bilingualMode": "both",  # both | zh | orig
    "topmost": True,
    "locked": False,
    "x": None,
    "y": None,
}

DEFAULT_VIDEO_SUB_STYLE: dict[str, Any] = {
    "fontFamily": "Microsoft YaHei UI",
    "fontWeight": "bold",
    "fontSize": 34,
    "color": "#FFFFFF",
    "secondaryColor": "#DCE1EB",
    "secondaryScale": 74,
    "outlineColor": "#000000",
    "outlineWidth": 3,
    "shadow": 2,
    "bgColor": "#090A0D",
    "bgAlpha": 55,            # 0..100
    "bgTransparent": True,
    "align": "center",        # center | left | right
    "marginV": 48,
    "bilingualMode": "both",  # both | zh | orig
    "radius": 10,
}

VIDEO_SUB_PRESETS: dict[str, dict[str, Any]] = {
    "经典黑金": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 34,
        "color": "#FFFFFF",
        "secondaryColor": "#E6C98A",
        "secondaryScale": 74,
        "outlineColor": "#000000",
        "outlineWidth": 3,
        "shadow": 1,
        "bgColor": "#090A0D",
        "bgAlpha": 72,
        "bgTransparent": False,
        "align": "center",
        "marginV": 48,
        "radius": 12,
    },
    "电影无底": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 38,
        "color": "#FFFFFF",
        "secondaryColor": "#DCE1EB",
        "secondaryScale": 70,
        "outlineColor": "#000000",
        "outlineWidth": 4,
        "shadow": 2,
        "bgColor": "#000000",
        "bgAlpha": 0,
        "bgTransparent": True,
        "align": "center",
        "marginV": 52,
        "radius": 10,
    },
    "日系清爽": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 32,
        "color": "#F7FAFF",
        "secondaryColor": "#9DC3F5",
        "secondaryScale": 74,
        "outlineColor": "#0B1220",
        "outlineWidth": 2,
        "shadow": 1,
        "bgColor": "#141824",
        "bgAlpha": 78,
        "bgTransparent": False,
        "align": "center",
        "marginV": 48,
        "radius": 14,
    },
    "极简胶囊": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 30,
        "color": "#FFFFFF",
        "secondaryColor": "#A5ACB8",
        "secondaryScale": 72,
        "outlineColor": "#000000",
        "outlineWidth": 2,
        "shadow": 0,
        "bgColor": "#111318",
        "bgAlpha": 82,
        "bgTransparent": False,
        "align": "center",
        "marginV": 44,
        "radius": 20,
    },
}

OVERLAY_PRESETS: dict[str, dict[str, Any]] = {
    "经典黑金": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 30,
        "nextScale": 72,
        "color": "#FFFFFF",
        "nextColor": "#C8CDD6",
        "outlineColor": "#000000",
        "outlineWidth": 3,
        "shadow": 1,
        "nextPos": "bottom",
        "align": "center",
        "lineGap": 8,
        "radius": 14,
        "bgColor": "#090A0D",
        "bgAlpha": 72,
        "bgTransparent": False,
        "showAccent": True,
        "accentColor": "#E85D2A",
        "showCur": True,
        "showNext": True,
        "hideEmpty": False,
    },
    "电影无底": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 36,
        "nextScale": 68,
        "color": "#FFFFFF",
        "nextColor": "#DCE1EB",
        "outlineColor": "#000000",
        "outlineWidth": 4,
        "shadow": 2,
        "nextPos": "bottom",
        "align": "center",
        "lineGap": 8,
        "radius": 12,
        "bgColor": "#000000",
        "bgAlpha": 0,
        "bgTransparent": True,
        "showAccent": False,
        "accentColor": "#E85D2A",
        "showCur": True,
        "showNext": True,
        "hideEmpty": False,
    },
    "日系清爽": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 28,
        "nextScale": 74,
        "color": "#F7FAFF",
        "nextColor": "#9DC3F5",
        "outlineColor": "#0B1220",
        "outlineWidth": 2,
        "shadow": 1,
        "nextPos": "bottom",
        "align": "center",
        "lineGap": 6,
        "radius": 16,
        "bgColor": "#141824",
        "bgAlpha": 78,
        "bgTransparent": False,
        "showAccent": True,
        "accentColor": "#5DA9FF",
        "showCur": True,
        "showNext": True,
        "hideEmpty": False,
    },
    "极简胶囊": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 28,
        "nextScale": 70,
        "color": "#FFFFFF",
        "nextColor": "#A5ACB8",
        "outlineColor": "#000000",
        "outlineWidth": 2,
        "shadow": 0,
        "nextPos": "bottom",
        "align": "center",
        "lineGap": 6,
        "radius": 22,
        "bgColor": "#111318",
        "bgAlpha": 82,
        "bgTransparent": False,
        "showAccent": False,
        "accentColor": "#E85D2A",
        "showCur": True,
        "showNext": False,
        "hideEmpty": False,
    },
}

DEFAULT_LOCAL_PROVIDER_ID = "local-galtransl"

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 2,
    "theme": "dark",                 # dark | light | auto
    "language": "ja",                # auto | ja | en | ko | zh
    "asr_model": "small",            # base | small | medium | large-v3-turbo
    "output_mode": "bilingual",      # bilingual | zh-only | raw-only
    "reuse_video": True,
    "cookies_browser": "none",       # none | edge | chrome | firefox | brave
    "burn_soft_sub": False,
    "extra_info": "",
    "active_provider_id": DEFAULT_LOCAL_PROVIDER_ID,
    "providers": [],                 # list of dicts: {id, name, kind, base_url, api_key, model}
    "auto_start_llama": False,
    "llama_port": 8124,
    "llama_gpu_layers": 99,
    "llama_ctx_size": 8192,
    "translate_model_path": "",
    "ffmpeg_path": "",
    "ytdlp_path": "",
    "llama_server_path": "",
    "output_dir": str(DEFAULT_OUTPUT_DIR),
    "cache_dir": str(DEFAULT_WORK_DIR),
    "video_cache": {},               # url -> local video path
    "last_video": "",
    "last_srt": "",
    "subtitle_offset_ms": 0,
    "player_volume": 80,
    "media_mode": "video",           # video | audio
    "recent_tasks": [],              # newest first, max 15
    "overlay": copy.deepcopy(DEFAULT_OVERLAY_STYLE),
    "video_sub_style": copy.deepcopy(DEFAULT_VIDEO_SUB_STYLE),
}


def ensure_runtime_dirs() -> None:
    """Create writable data/tmp/work/output directories."""
    for d in (DATA_DIR, TMP_DIR, DEFAULT_WORK_DIR, DEFAULT_OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def safe_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return process env with safe UTF-8 and writable TMP/TEMP."""
    ensure_runtime_dirs()
    env = dict(os.environ if base_env is None else base_env)
    tmp_str = str(TMP_DIR)
    env["TMP"] = tmp_str
    env["TEMP"] = tmp_str
    env["TMPDIR"] = tmp_str
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("ELECTRON_RUN_AS_NODE", None)
    return env


def _deep_merge(defaults: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(defaults)
    for k, v in incoming.items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class ConfigStore:
    """Thread-safe-enough JSON configuration wrapper for desktop state."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else CONFIG_PATH
        self.data: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self.load()

    def load(self) -> dict[str, Any]:
        ensure_runtime_dirs()
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        existed = self.path.is_file()
        if existed:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg = _deep_merge(DEFAULT_CONFIG, raw)
            except Exception:
                cfg = copy.deepcopy(DEFAULT_CONFIG)
        self.data = cfg
        if not existed:
            self.save()
        return self.data

    def save(self) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.path)
            return True
        except Exception:
            try:
                self.path.write_text(
                    json.dumps(self.data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                return True
            except Exception:
                return False

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any, autosave: bool = True) -> None:
        self.data[key] = value
        if autosave:
            self.save()

    @property
    def overlay(self) -> dict[str, Any]:
        ov = self.data.get("overlay")
        if not isinstance(ov, dict):
            ov = copy.deepcopy(DEFAULT_OVERLAY_STYLE)
            self.data["overlay"] = ov
        return ov

    def update_overlay(self, patch: dict[str, Any], autosave: bool = True) -> dict[str, Any]:
        self.overlay.update(patch)
        if autosave:
            self.save()
        return self.overlay

    @property
    def video_sub_style(self) -> dict[str, Any]:
        vs = self.data.get("video_sub_style")
        if not isinstance(vs, dict):
            vs = copy.deepcopy(DEFAULT_VIDEO_SUB_STYLE)
            self.data["video_sub_style"] = vs
        else:
            for k, v in DEFAULT_VIDEO_SUB_STYLE.items():
                vs.setdefault(k, copy.deepcopy(v))
        return vs

    def update_video_sub_style(self, patch: dict[str, Any], autosave: bool = True) -> dict[str, Any]:
        self.video_sub_style.update(patch)
        if autosave:
            self.save()
        return self.video_sub_style

    def recent_tasks(self) -> list[dict[str, Any]]:
        raw = self.data.get("recent_tasks")
        if not isinstance(raw, list):
            self.data["recent_tasks"] = []
            return []
        return [item for item in raw if isinstance(item, dict)]

    def add_recent_task(self, entry: dict[str, Any], autosave: bool = True) -> list[dict[str, Any]]:
        if not isinstance(entry, dict):
            return self.recent_tasks()
        rec = dict(entry)
        task_id = str(rec.get("task_id") or "").strip().lower()
        media_key = str(rec.get("media_path") or "").strip().lower()
        srt_key = str(rec.get("srt_path") or "").strip().lower()
        rec.setdefault("timestamp", int(time.time()))

        existing = self.recent_tasks()
        filtered: list[dict[str, Any]] = []
        for item in existing:
            itid = str(item.get("task_id") or "").strip().lower()
            im = str(item.get("media_path") or "").strip().lower()
            isr = str(item.get("srt_path") or "").strip().lower()
            if task_id and itid:
                if itid == task_id:
                    continue
            elif not task_id and not itid and im == media_key and isr == srt_key:
                continue
            filtered.append(item)

        updated = [rec] + filtered[:14]
        self.data["recent_tasks"] = updated
        if autosave:
            self.save()
        return updated

    def output_dir(self) -> Path:
        raw = str(self.data.get("output_dir") or "").strip()
        p = Path(raw) if raw else DEFAULT_OUTPUT_DIR
        p.mkdir(parents=True, exist_ok=True)
        return p

    def cache_dir(self) -> Path:
        raw = str(self.data.get("cache_dir") or "").strip()
        p = Path(raw) if raw else DEFAULT_WORK_DIR
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_cached_video(self, url: str) -> Path | None:
        key = (url or "").strip()
        if not key:
            return None
        table = self.data.get("video_cache") or {}
        hit = table.get(key)
        if hit and Path(hit).is_file():
            return Path(hit)
        return None

    def remember_video(self, url: str, path: Path) -> None:
        key = (url or "").strip()
        if not key:
            return
        table = self.data.setdefault("video_cache", {})
        table[key] = str(path)
        self.save()

    def get_provider(self, provider_id: str | None = None) -> dict[str, Any] | None:
        pid = provider_id or str(self.data.get("active_provider_id") or DEFAULT_LOCAL_PROVIDER_ID)
        if pid == DEFAULT_LOCAL_PROVIDER_ID:
            port = int(self.data.get("llama_port") or 8124)
            return {
                "id": DEFAULT_LOCAL_PROVIDER_ID,
                "name": "本地 GalTransl (llama-server)",
                "kind": "local",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "api_key": "",
                "model": "galtransl",
            }
        for p in self.data.get("providers") or []:
            if isinstance(p, dict) and p.get("id") == pid:
                return p
        return None
