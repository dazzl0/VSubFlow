"""Native faster-whisper ASR engine (PyAV-free WAV loading, CUDA float16 with CPU fallback)."""
from __future__ import annotations

import gc
import os
import re
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .asr_checkpoint import ASRCheckpointStore, compute_asr_fingerprint, compute_wav_pcm_digest
from .srt import Cue
from .tools import find_whisper_snapshot, primary_whisper_hub, register_cuda_dll_dirs

DEFAULT_CHUNK_SEC = 900.0
DEFAULT_OVERLAP_SEC = 8.0
DEFAULT_SEARCH_WINDOW_SEC = 15.0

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


def _decode_pcm_frames(frames: bytes, sampwidth: int, channels: int) -> np.ndarray:
    if not frames:
        return np.zeros(0, dtype=np.float32)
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


def probe_wav_info(wav_path: Path) -> tuple[int, int, int]:
    """Return `(sample_rate, total_frames, channels)` from WAV header without loading audio."""
    with wave.open(str(wav_path), "rb") as wf:
        return int(wf.getframerate()), int(wf.getnframes()), int(wf.getnchannels())


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Decode a PCM WAV file directly into float32 mono numpy array (bypasses PyAV)."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    return _decode_pcm_frames(frames, sampwidth, channels)


def read_wav_segment_float32(wav_path: Path, start_frame: int, num_frames: int) -> np.ndarray:
    """Decode ONLY `[start_frame, start_frame + num_frames)` into a float32 mono array."""
    if num_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    with wave.open(str(wav_path), "rb") as wf:
        total = int(wf.getnframes())
        channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        pos = max(0, min(total, int(start_frame)))
        count = max(0, min(total - pos, int(num_frames)))
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        wf.setpos(pos)
        frames = wf.readframes(count)
    return _decode_pcm_frames(frames, sampwidth, channels)


def _find_quietest_split_frame(
    wav_path: Path,
    search_start: int,
    search_end: int,
    sample_rate: int,
    window_sec: float = 0.25,
) -> int:
    """Stream-scan `[search_start, search_end)` once and return midpoint of the quietest full window."""
    if search_end <= search_start:
        return search_start
    span = search_end - search_start
    seg = read_wav_segment_float32(wav_path, search_start, span)
    if len(seg) == 0:
        return (search_start + search_end) // 2
    win_frames = max(1, int(round(window_sec * sample_rate)))
    if len(seg) < win_frames:
        return search_start + len(seg) // 2
    min_full = max(1, win_frames // 2)
    best_frame = (search_start + search_end) // 2
    best_rms = float("inf")
    pos = 0
    while pos + min_full <= len(seg):
        take = min(win_frames, len(seg) - pos)
        win = seg[pos : pos + take]
        rms = float(np.sqrt(np.mean(win * win)))
        if rms < best_rms:
            best_rms = rms
            best_frame = search_start + pos + take // 2
        pos += win_frames
    return best_frame


def plan_audio_chunks(
    wav_path: Path,
    *,
    chunk_sec: float = DEFAULT_CHUNK_SEC,
    overlap_sec: float = DEFAULT_OVERLAP_SEC,
    search_window_sec: float = DEFAULT_SEARCH_WINDOW_SEC,
) -> list[tuple[int, int, int]]:
    """Plan overlapping `(start_frame, end_frame, sample_rate)` chunks aligned to quiet valleys."""
    sr, total_frames, _channels = probe_wav_info(wav_path)
    if total_frames <= 0 or sr <= 0:
        return []
    chunk_frames = max(sr, int(round(float(chunk_sec) * sr)))
    if total_frames <= chunk_frames:
        return [(0, total_frames, sr)]

    overlap_frames = max(0, min(chunk_frames // 4, int(round(float(overlap_sec) * sr))))
    search_frames = max(0, min(chunk_frames // 3, int(round(float(search_window_sec) * sr))))
    min_advance = max(sr, chunk_frames // 3)
    min_tail_frames = max(sr, int(round(chunk_frames * 0.35)))

    splits: list[int] = [0]
    cur = 0
    while cur + chunk_frames + min_tail_frames < total_frames:
        nominal = cur + chunk_frames
        lo = max(cur + min_advance, nominal - search_frames)
        hi = min(total_frames - min_advance // 2, nominal + search_frames)
        if hi <= lo:
            best = nominal
        else:
            best = _find_quietest_split_frame(wav_path, lo, hi, sr)
        if best <= cur or best >= total_frames:
            break
        splits.append(best)
        cur = best
    splits.append(total_frames)

    plan: list[tuple[int, int, int]] = []
    for i in range(len(splits) - 1):
        raw_start = splits[i]
        raw_end = splits[i + 1]
        start = 0 if i == 0 else max(0, raw_start - overlap_frames)
        end = total_frames if i == len(splits) - 2 else min(total_frames, raw_end + overlap_frames)
        if end > start:
            plan.append((start, end, sr))
    return plan


def _norm_cue_text(text: str) -> str:
    return re.sub(r"[\s。、，,.\-!?！？「」『』()（）]+", "", (text or "").strip()).casefold()


def _cue_overlap_iou(a: Cue, b: Cue) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if union > 0 else 0.0


def merge_chunk_cues(
    accumulated: Sequence[Cue],
    chunk_cues: Sequence[Cue],
    *,
    boundary_sec: float,
    overlap_sec: float,
) -> list[Cue]:
    """Merge `chunk_cues` (already in absolute seconds) into `accumulated`.

    Deduplicates ONLY against prior-chunk cues with real time overlap (never drops distinct
    repeated short cues inside the same chunk), and replaces a truncated previous tail cue
    when the next chunk carries a more complete overlapping utterance.
    """
    if not accumulated:
        return sorted((Cue(c.start, c.end, c.text) for c in chunk_cues), key=lambda c: (c.start, c.end))
    if not chunk_cues:
        return [Cue(c.start, c.end, c.text) for c in accumulated]

    zone_lo = boundary_sec - overlap_sec - 0.75
    zone_hi = boundary_sec + overlap_sec + 0.75
    result = [Cue(c.start, c.end, c.text) for c in accumulated]
    # Track indices strictly from `accumulated` (never self-pollute with `chunk_cues`)
    prev_zone_indices = [
        idx for idx, c in enumerate(result) if c.end >= zone_lo and c.start <= zone_hi
    ]
    replaced_indices: set[int] = set()

    for cand in chunk_cues:
        cand_norm = _norm_cue_text(cand.text)
        in_zone = cand.end >= zone_lo and cand.start <= zone_hi
        if not in_zone:
            result.append(Cue(cand.start, cand.end, cand.text))
            continue

        skip = False
        replace_idx: int | None = None
        for r_idx in prev_zone_indices:
            if r_idx in replaced_indices:
                continue
            ex = result[r_idx]
            inter = min(ex.end, cand.end) - max(ex.start, cand.start)
            if inter <= 0.0:
                # Non-overlapping cues are NEVER merged/dropped solely by text equality
                continue
            ex_norm = _norm_cue_text(ex.text)
            iou = _cue_overlap_iou(ex, cand)
            ex_dur = max(0.01, ex.end - ex.start)
            ex_covered = inter / ex_dur
            cand_is_more_complete = (
                ex_covered >= 0.65
                and abs(cand.start - ex.start) <= 0.35
                and ex.end >= boundary_sec
                and (
                    (
                        bool(ex_norm)
                        and ex_norm in cand_norm
                        and len(cand_norm) > len(ex_norm)
                        and cand.end > ex.end + 0.15
                    )
                    or (
                        ex_norm == cand_norm
                        and cand.end > ex.end + 0.25
                    )
                )
            )
            if cand_is_more_complete:
                replace_idx = r_idx
                break

            if iou >= 0.50:
                if cand_norm == ex_norm or (cand_norm and cand_norm in ex_norm) or iou >= 0.75:
                    skip = True
                    break
            elif (
                cand_norm
                and cand_norm in ex_norm
                and ex.start <= cand.start + 0.1
                and ex.end >= cand.end - 0.1
            ):
                skip = True
                break

        if replace_idx is not None:
            result[replace_idx] = Cue(cand.start, cand.end, cand.text)
            replaced_indices.add(replace_idx)
        elif not skip:
            result.append(Cue(cand.start, cand.end, cand.text))

    result.sort(key=lambda c: (c.start, c.end))
    return result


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
    *,
    time_offset_sec: float = 0.0,
    base_cue_count: int = 0,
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
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("语音识别已取消")
    dur = total_duration or float(getattr(info, "duration", 0.0) or 0.0)
    if on_log and time_offset_sec == 0.0:
        detected = getattr(info, "language", lang or "?")
        prob = getattr(info, "language_probability", 0.0) or 0.0
        on_log(f"音频时长 {dur:.1f}s，语言={detected} ({prob:.0%})")

    cues: list[Cue] = []
    for seg in segments:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("语音识别已取消")
        text = (seg.text or "").strip()
        abs_start = time_offset_sec + float(seg.start)
        abs_end = time_offset_sec + float(seg.end)
        if text:
            cues.append(Cue(start=abs_start, end=abs_end, text=text))
            if on_log:
                on_log(f"  [{abs_start:6.1f}s] {text}")
        if dur > 0 and on_progress:
            frac = max(0.0, min(1.0, abs_end / dur))
            on_progress(frac, f"语音识别 {frac * 100:.0f}%（已出 {base_cue_count + len(cues)} 句）")
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("语音识别已取消")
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
    *,
    chunk_sec: float = DEFAULT_CHUNK_SEC,
    overlap_sec: float = DEFAULT_OVERLAP_SEC,
    search_window_sec: float = DEFAULT_SEARCH_WINDOW_SEC,
    checkpoint_dir: Path | None = None,
    media_identity_path: Path | None = None,
    on_chunk_done: Callable[[int, int, list[Cue]], None] | None = None,
    clear_checkpoint_on_complete: bool = True,
    on_checkpoint_ready: Callable[[Callable[[], None]], None] | None = None,
) -> list[Cue]:
    """Transcribe WAV file into Cue list with streaming chunking, checkpoints, and CUDA->CPU fallback."""
    wav_p = Path(audio_path)
    resolved_tier = tier if tier in ASR_TIERS else "small"
    meta = ASR_TIERS[resolved_tier]
    snap = find_whisper_snapshot(meta["repo"])
    model_source = str(snap) if snap else meta["repo"]
    if on_log:
        if snap:
            on_log(f"复用本地 Whisper 缓存：{snap.name} ({meta['label']})")
        else:
            on_log(f"本地未找到 {meta['label']} 缓存，首次运行将自动下载…")

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("语音识别已取消")

    sr, total_frames, _channels = probe_wav_info(wav_p)
    if not total_duration and sr > 0 and total_frames > 0:
        total_duration = total_frames / float(sr)

    chunk_plan = plan_audio_chunks(
        wav_p,
        chunk_sec=chunk_sec,
        overlap_sec=overlap_sec,
        search_window_sec=search_window_sec,
    )

    # Short audio: preserve single-pass behavior with zero chunking overhead
    if len(chunk_plan) <= 1:
        audio_data = load_wav_float32(wav_p)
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
            if model is not None:
                del model
            gc.collect()

    # Long audio: streaming chunked decode + silence-aligned boundaries + incremental checkpointing
    ckpt: ASRCheckpointStore | None = None
    completed: dict[int, list[Cue]] = {}
    if checkpoint_dir is not None:
        pcm_digest = compute_wav_pcm_digest(wav_p)
        fp = (
            compute_asr_fingerprint(
                wav_p,
                tier=resolved_tier,
                language=language,
                chunk_sec=chunk_sec,
                overlap_sec=overlap_sec,
                extra_info=extra_info,
                pcm_digest=pcm_digest,
            )
            if pcm_digest
            else ""
        )
        if fp:
            ckpt = ASRCheckpointStore(checkpoint_dir, fp)
            completed = ckpt.load_matching(total_frames, sr, chunk_plan)
            if completed and on_log:
                on_log(f"检测到可恢复检查点：已完成 {len(completed)}/{len(chunk_plan)} 块")
        elif on_log:
            on_log("无法计算完整音频内容指纹，已安全禁用本次检查点复用")

    if on_log:
        on_log(f"长音频启用分块识别：共 {len(chunk_plan)} 块（目标块长 {chunk_sec:.0f}s，重叠 {overlap_sec:.0f}s）")

    model = None
    backend = ""
    chunk_results: list[list[Cue]] = [[] for _ in chunk_plan]
    cum_cues = 0
    try:
        for cidx, (start_frame, end_frame, chunk_sr) in enumerate(chunk_plan):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("语音识别已取消")
            if cidx in completed:
                chunk_results[cidx] = completed[cidx]
                cum_cues += len(completed[cidx])
                if on_log:
                    on_log(f"  跳过已完成分块 {cidx + 1}/{len(chunk_plan)}（{len(completed[cidx])} 句）")
                if on_progress:
                    frac = end_frame / float(total_frames)
                    on_progress(frac, f"已恢复分块 {cidx + 1}/{len(chunk_plan)}")
                if on_chunk_done:
                    on_chunk_done(cidx, len(chunk_plan), list(completed[cidx]))
                continue

            if model is None:
                model, backend = _load_model(model_source, on_log=on_log)
                if on_log:
                    on_log(f"Whisper 就绪（后端：{backend}）")

            seg_audio = read_wav_segment_float32(wav_p, start_frame, end_frame - start_frame)
            offset_sec = start_frame / float(chunk_sr)
            try:
                try:
                    cues_i = _run_transcribe_iter(
                        model,
                        seg_audio,
                        language,
                        extra_info,
                        total_duration,
                        cancel_event,
                        on_log,
                        on_progress,
                        time_offset_sec=offset_sec,
                        base_cue_count=cum_cues,
                    )
                except InterruptedError:
                    raise
                except Exception as exc:
                    if backend.startswith("cuda"):
                        if on_log:
                            on_log(f"分块 {cidx + 1} GPU 推理异常（{exc}），切换至 CPU (int8) 重试…")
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
                        backend = "cpu/int8"
                        cues_i = _run_transcribe_iter(
                            model,
                            seg_audio,
                            language,
                            extra_info,
                            total_duration,
                            cancel_event,
                            on_log,
                            on_progress,
                            time_offset_sec=offset_sec,
                            base_cue_count=cum_cues,
                        )
                    else:
                        raise
            finally:
                del seg_audio
                gc.collect()

            chunk_results[cidx] = cues_i
            cum_cues += len(cues_i)
            if ckpt is not None:
                ckpt.save_chunk(cidx, cues_i, total_frames, sr, chunk_plan)
            if on_chunk_done:
                on_chunk_done(cidx, len(chunk_plan), list(cues_i))
    finally:
        if model is not None:
            del model
        gc.collect()

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("语音识别已取消")

    merged = chunk_results[0]
    for i in range(1, len(chunk_plan)):
        boundary_sec = ((chunk_plan[i - 1][1] + chunk_plan[i][0]) / 2.0) / float(sr)
        merged = merge_chunk_cues(merged, chunk_results[i], boundary_sec=boundary_sec, overlap_sec=overlap_sec)

    # All chunks completed cleanly: clear now (direct call) or hand cleanup hook to caller
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("语音识别已取消")
    if ckpt is not None:
        if clear_checkpoint_on_complete:
            ckpt.clear()
        elif on_checkpoint_ready is not None:
            on_checkpoint_ready(ckpt.clear)
    return merged
