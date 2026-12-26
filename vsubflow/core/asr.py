"""Native faster-whisper ASR engine (PyAV-free WAV loading, CUDA float16 with CPU fallback)."""
from __future__ import annotations

import gc
import os
import threading
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .srt import Cue
from .tools import find_whisper_snapshot, primary_whisper_hub, register_cuda_dll_dirs

ASR_TIERS: dict[str, dict[str, Any]] = {
    "base": {
        "label": "标准 (base)",
        "repo": "Systran/faster-whisper-base",
        "size_mb": 145,
        "note": "速度极快，适合快速试听和简单对话",
    },
    "small": {
        "label": "均衡 (small)",
        "repo": "Systran/faster-whisper-small",
        "size_mb": 480,
        "note": "推荐日常使用，准确率与速度平衡",
    },
    "medium": {
        "label": "高精 (medium)",
        "repo": "Systran/faster-whisper-medium",
        "size_mb": 1530,
        "note": "适合口音重或术语较多的视频",
    },
    "large-v3-turbo": {
        "label": "旗舰 (large-v3-turbo)",
        "repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "size_mb": 1620,
        "note": "日语/英语/杂谈/歌回准确率最高",
    },
}


def list_asr_models() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, meta in ASR_TIERS.items():
        snap = find_whisper_snapshot(meta["repo"])
        out.append({
            "key": key,
            "label": meta["label"],
            "repo": meta["repo"],
            "size_mb": meta["size_mb"],
            "note": meta["note"],
            "installed": snap is not None,
            "path": str(snap) if snap else "",
        })
    return out


def download_asr_model(
    tier: str,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    meta = ASR_TIERS.get(tier)
    if not meta:
        raise ValueError(f"未知识别模型档位：{tier}")

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import snapshot_download

    repo = meta["repo"]
    hub = primary_whisper_hub()
    if on_log:
        on_log(f"开始下载识别模型：{meta['label']} ({repo}) -> {hub}")
    if on_progress:
        on_progress(0.05, f"正在连接 HuggingFace 下载 {tier}…")

    slug = "models--" + repo.replace("/", "--")
    target = hub / slug
    stop = threading.Event()
    total_bytes = meta["size_mb"] * 1024 * 1024

    def _watch() -> None:
        last = 0.0
        while not stop.wait(1.5):
            try:
                cur = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
            except Exception:
                cur = 0
            pct = min(0.96, 0.05 + 0.91 * (cur / total_bytes if total_bytes else 0.0))
            if pct - last >= 0.02:
                last = pct
                if on_progress:
                    on_progress(pct, f"下载模型 {tier} {pct * 100:.0f}%")

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()
    try:
        path = snapshot_download(repo_id=repo, cache_dir=str(hub))
    finally:
        stop.set()

    if on_progress:
        on_progress(1.0, f"模型 {tier} 已就绪")
    if on_log:
        on_log(f"识别模型下载完成：{path}")
    return Path(path)


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Decode a PCM WAV file directly into float32 mono numpy array (bypasses PyAV)."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"不支持的 WAV 位深：{sampwidth * 8} bit")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


def _has_cuda() -> bool:
    try:
        register_cuda_dll_dirs()
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _load_model(model_source: str, on_log: Callable[[str], None] | None = None):
    dll_dirs = register_cuda_dll_dirs()
    from faster_whisper import WhisperModel

    download_root = str(primary_whisper_hub())
    if _has_cuda():
        try:
            if on_log:
                extra = f"（已挂接 CUDA 库：{dll_dirs[0]}）" if dll_dirs else ""
                on_log(f"检测到 NVIDIA CUDA，尝试使用 GPU (float16) 加速加载 Whisper…{extra}")
            model = WhisperModel(
                model_source,
                device="cuda",
                compute_type="float16",
                download_root=download_root,
            )
            return model, "cuda/float16"
        except Exception as exc:
            if on_log:
                on_log(f"CUDA 初始化失败（{exc}），自动回退到 CPU (int8)")

    if on_log:
        on_log("使用 CPU (int8) 加载 Whisper 模型…")
    model = WhisperModel(
        model_source,
        device="cpu",
        compute_type="int8",
        download_root=download_root,
    )
    return model, "cpu/int8"


def _run_transcribe_iter(
    model,
    audio_data: np.ndarray,
    language: str,
    extra_info: str,
    total_duration: float,
    cancel_event: threading.Event | None,
    on_log: Callable[[str], None] | None,
    on_progress: Callable[[float, str], None] | None,
) -> list[Cue]:
    lang = None if not language or language == "auto" else language
    kwargs: dict[str, Any] = {
        "language": lang,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 450},
        "beam_size": 5,
    }
    if extra_info.strip():
        kwargs["initial_prompt"] = extra_info.strip()

    segments, info = model.transcribe(audio_data, **kwargs)
    dur = total_duration or float(getattr(info, "duration", 0.0) or 0.0)
    if on_log:
        detected = getattr(info, "language", lang or "?")
        prob = getattr(info, "language_probability", 0.0) or 0.0
        on_log(f"音频时长 {dur:.1f}s，语言={detected} ({prob:.0%})")

    cues: list[Cue] = []
    for seg in segments:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("语音识别已取消")
        text = (seg.text or "").strip()
        if text:
            cues.append(Cue(start=float(seg.start), end=float(seg.end), text=text))
            if on_log:
                on_log(f"  [{seg.start:6.1f}s] {text}")
        if dur > 0 and on_progress:
            frac = max(0.0, min(1.0, float(seg.end) / dur))
            on_progress(frac, f"语音识别 {frac * 100:.0f}%（已出 {len(cues)} 句）")
    return cues


def transcribe_audio(
    audio_path: Path,
    tier: str = "small",
    language: str = "ja",
    extra_info: str = "",
    total_duration: float = 0.0,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> list[Cue]:
    """Transcribe WAV file into Cue list via numpy array with CUDA->CPU fallback and VRAM cleanup."""
    meta = ASR_TIERS.get(tier) or ASR_TIERS["small"]
    snap = find_whisper_snapshot(meta["repo"])
    model_source = str(snap) if snap else meta["repo"]
    if on_log:
        if snap:
            on_log(f"复用本地 Whisper 缓存：{snap.name} ({meta['label']})")
        else:
            on_log(f"本地未找到 {meta['label']} 缓存，首次运行将自动下载…")

    # Decode WAV via stdlib wave + numpy (avoids av 19 metadata_errors incompatibility)
    audio_data = load_wav_float32(Path(audio_path))
    if not total_duration and len(audio_data) > 0:
        total_duration = len(audio_data) / 16000.0

    model = None
    backend = ""
    try:
        model, backend = _load_model(model_source, on_log=on_log)
        if on_log:
            on_log(f"Whisper 就绪（后端：{backend}）")
        return _run_transcribe_iter(
            model, audio_data, language, extra_info, total_duration,
            cancel_event, on_log, on_progress,
        )
    except InterruptedError:
        raise
    except Exception as exc:
        if backend.startswith("cuda"):
            if on_log:
                on_log(f"GPU 推理异常（{exc}），自动切换至 CPU (int8) 重试…")
            del model
            model = None
            gc.collect()
            from faster_whisper import WhisperModel
            model = WhisperModel(
                model_source,
                device="cpu",
                compute_type="int8",
                download_root=str(primary_whisper_hub()),
            )
            return _run_transcribe_iter(
                model, audio_data, language, extra_info, total_duration,
                cancel_event, on_log, on_progress,
            )
        raise
    finally:
        # Explicitly free Whisper VRAM before local GalTransl runs on 8GB GPUs
        if model is not None:
            del model
        gc.collect()
