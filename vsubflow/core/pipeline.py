"""QThread pipeline orchestrating Download/Sniff -> ASR -> Translate -> Export."""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from .asr import transcribe_audio
from .audio_scraper import download_direct_audio, is_audio_file, sniff_web_audio
from .config import ConfigStore
from .downloader import (
    download_audio_only,
    download_video,
    extract_audio_wav,
    is_url,
    probe_media_info,
)
from .llama_service import LlamaService
from .srt import merge_bilingual, write_srt
from .task_store import (
    classify_task_error,
    create_task_download_dir,
    create_task_output_dir,
    generate_task_id,
    safe_stem,
    sanitize_source_for_metadata,
    sanitize_text_for_display,
    validate_url_input,
    write_task_metadata,
)
from .tools import find_ffmpeg, find_ytdlp
from .translator import translate_cues


def _safe_stem(name: str) -> str:
    return safe_stem(name)


@dataclass
class TaskResult:
    video_path: str
    raw_srt: str
    zh_srt: str
    bilingual_srt: str
    primary_srt: str
    cue_count: int
    elapsed_sec: float
    failed_translations: int
    output_dir: str
    is_audio: bool = False
    title: str = ""
    task_id: str = ""


class TranscribeWorker(QThread):
    """Background worker executing the full video/audio subtitle workflow."""

    stepChanged = Signal(int, str)          # (step_index 0..3, step_label)
    progressChanged = Signal(float, str)    # (0.0..1.0, status_text)
    logMessage = Signal(str)
    finishedOk = Signal(object)             # TaskResult
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        source: str,
        cfg_store: ConfigStore,
        llama_service: LlamaService,
        language: str,
        asr_model: str,
        output_mode: str,
        extra_info: str = "",
        reuse_video: bool = True,
        media_mode: str = "video",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.source = source.strip()
        self.cfg_store = cfg_store
        self.llama_service = llama_service
        self.language = language
        self.asr_model = asr_model
        self.output_mode = output_mode  # bilingual | zh-only | raw-only
        self.extra_info = extra_info.strip()
        self.reuse_video = reuse_video
        self.media_mode = "audio" if (media_mode or "").strip().lower() == "audio" else "video"
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _log(self, msg: str) -> None:
        self.logMessage.emit(sanitize_text_for_display(str(msg)))

    def _acquire_url_audio(
        self,
        cache_dir: Path,
        task_id: str,
        ytdlp: str,
        ffmpeg: str,
        cookies_browser: str,
    ) -> tuple[Path, str]:
        """Acquire audio from a URL: try yt-dlp audio-only first, then fall back to webpage audio sniffing."""
        cache_key = f"audio::{self.source}"
        if self.reuse_video:
            cached = self.cfg_store.get_cached_video(cache_key)
            if cached:
                self._log(f"复用已下载缓存音频：{cached.name}")
                self.progressChanged.emit(0.18, "已复用缓存音频")
                return cached, cached.stem

        title = ""
        media: Path | None = None
        ytdlp_err: Exception | None = None
        _, dl_dir = create_task_download_dir(cache_dir, task_id=task_id)

        if ytdlp and Path(ytdlp).is_file():
            try:
                media = download_audio_only(
                    self.source,
                    out_dir=dl_dir,
                    ytdlp_path=ytdlp,
                    ffmpeg_path=ffmpeg,
                    cookies_browser=cookies_browser,
                    cancel_event=self._cancel,
                    on_log=self._log,
                    on_progress=lambda f, txt: self.progressChanged.emit(0.02 + f * 0.16, txt),
                )
                title = media.stem
            except InterruptedError:
                raise
            except Exception as exc:
                ytdlp_err = exc
                self._log(f"yt-dlp 提取音频失败，自动切换网页音频嗅探：{sanitize_text_for_display(str(exc))}")

        if media is None:
            if self._cancel.is_set():
                raise InterruptedError("下载已取消")
            self.progressChanged.emit(0.04, "正在嗅探网页音频资源…")
            self._log(f"开始嗅探网页音频：{sanitize_source_for_metadata(self.source)}")
            items = sniff_web_audio(self.source)
            if not items:
                detail = f"（yt-dlp: {ytdlp_err}）" if ytdlp_err else ""
                raise RuntimeError(f"未能从该链接提取或嗅探到音频资源{detail}")
            chosen = items[0]
            title = chosen.title or Path(chosen.url).stem
            self._log(f"嗅探到 {len(items)} 条音频，选用：{chosen.title} ({chosen.ext}, {chosen.source_type})")
            media = download_direct_audio(
                chosen,
                out_dir=dl_dir,
                ffmpeg_path=ffmpeg,
                cancel_event=self._cancel,
                on_log=self._log,
                on_progress=lambda f, txt: self.progressChanged.emit(0.06 + f * 0.12, txt),
            )

        self.cfg_store.remember_video(cache_key, media)
        self._log(f"音频获取完成：{media}")
        return media, title or media.stem

    def run(self) -> None:
        t0 = time.monotonic()
        created_at = int(time.time())
        task_id = generate_task_id()
        wav_path: Path | None = None
        task_out_dir: Path | None = None
        stage = "init"
        meta: dict[str, object] = {
            "task_id": task_id,
            "source": "",
            "title": "",
            "media_mode": self.media_mode,
            "is_audio": self.media_mode == "audio",
            "language": self.language,
            "asr_model": self.asr_model,
            "output_mode": self.output_mode,
            "status": "running",
            "created_at": created_at,
            "cue_count": 0,
            "failed_translations": 0,
            "outputs": {},
        }
        try:
            meta["source"] = sanitize_source_for_metadata(self.source)
            cfg = self.cfg_store.data
            ffmpeg = find_ffmpeg(cfg)
            ytdlp = find_ytdlp(cfg)
            out_dir = self.cfg_store.output_dir()
            cache_dir = self.cfg_store.cache_dir()

            if not self.source:
                raise RuntimeError("请先粘贴音视频链接或选择本地媒体文件")

            # Step 0: Acquire video / audio
            stage = "acquire"
            step_label = "获取音频" if self.media_mode == "audio" else "获取视频"
            self.stepChanged.emit(0, step_label)
            self.progressChanged.emit(0.02, "准备媒体源…")
            title = ""

            if is_url(self.source):
                validate_url_input(self.source)
                if self.media_mode == "audio":
                    media, title = self._acquire_url_audio(
                        cache_dir=cache_dir,
                        task_id=task_id,
                        ytdlp=ytdlp,
                        ffmpeg=ffmpeg,
                        cookies_browser=str(cfg.get("cookies_browser") or "none"),
                    )
                else:
                    cached = self.cfg_store.get_cached_video(self.source) if self.reuse_video else None
                    if cached and not is_audio_file(cached):
                        media = cached
                        self._log(f"复用已下载缓存视频：{media.name}")
                        self.progressChanged.emit(0.18, "已复用缓存视频")
                    else:
                        _, dl_dir = create_task_download_dir(cache_dir, task_id=task_id)
                        media = download_video(
                            self.source,
                            out_dir=dl_dir,
                            ytdlp_path=ytdlp,
                            ffmpeg_path=ffmpeg,
                            cookies_browser=str(cfg.get("cookies_browser") or "none"),
                            cancel_event=self._cancel,
                            on_log=self._log,
                            on_progress=lambda f, txt: self.progressChanged.emit(0.02 + f * 0.16, txt),
                        )
                        self.cfg_store.remember_video(self.source, media)
                        self._log(f"下载完成：{media}")
                    title = media.stem
            else:
                media = Path(self.source)
                if not media.is_file():
                    raise RuntimeError(f"找不到本地文件：{media}")
                title = media.stem
                kind_txt = "音频" if is_audio_file(media) else "媒体"
                self._log(f"使用本地{kind_txt}：{media.name}")
                self.progressChanged.emit(0.18, f"本地{kind_txt}已就绪")

            if self._cancel.is_set():
                self.cancelled.emit()
                return

            # Detect pure-audio media (by extension or ffmpeg stream probe)
            is_audio = is_audio_file(media)
            if not is_audio and ffmpeg:
                probe = probe_media_info(media, ffmpeg)
                if probe.get("has_audio") and not probe.get("has_video"):
                    is_audio = True
            meta["is_audio"] = is_audio
            meta["title"] = title or media.stem

            # Step 1: Extract audio + ASR
            stage = "asr"
            self.stepChanged.emit(1, "语音识别")
            self.progressChanged.emit(0.20, "正在提取音频轨道…")
            wav_path, duration = extract_audio_wav(
                media, ffmpeg_path=ffmpeg, cancel_event=self._cancel, on_log=self._log
            )
            self._log(f"音频时长：{duration:.1f}s，启动 faster-whisper ({self.asr_model})…")

            raw_cues = transcribe_audio(
                wav_path,
                tier=self.asr_model,
                language=self.language,
                extra_info=self.extra_info,
                total_duration=duration,
                cancel_event=self._cancel,
                on_log=self._log,
                on_progress=lambda f, txt: self.progressChanged.emit(0.22 + f * 0.40, txt),
            )
            if not raw_cues:
                raise RuntimeError("未识别出任何语音字幕，请检查音轨或更换识别模型")

            stem = _safe_stem(title or media.stem)
            task_id, task_out_dir = create_task_output_dir(out_dir, stem, task_id=task_id)
            meta["task_id"] = task_id
            raw_srt = write_srt(task_out_dir / f"{stem}-raw.srt", raw_cues)
            meta["cue_count"] = len(raw_cues)
            meta["status"] = "transcribed"
            meta["outputs"] = {"raw_srt": raw_srt.name}
            write_task_metadata(task_out_dir, meta)
            self._log(f"识别完成：共 {len(raw_cues)} 句 -> {task_out_dir.name}/{raw_srt.name}")

            if self._cancel.is_set():
                meta["status"] = "cancelled"
                write_task_metadata(task_out_dir, meta)
                self.cancelled.emit()
                return

            # Step 2: Translate (optional)
            zh_srt_str = ""
            bilingual_srt_str = ""
            primary_srt = str(raw_srt)
            failed_count = 0

            if self.output_mode != "raw-only":
                stage = "translate"
                self.stepChanged.emit(2, "字幕翻译")
                self.progressChanged.emit(0.64, "准备翻译服务…")
                provider = self.cfg_store.get_provider()
                if not provider:
                    raise RuntimeError("未找到可用的翻译模型供应商，请在「模型」页配置")

                if provider.get("kind") == "local":
                    if not self.llama_service.probe(timeout=1.0):
                        self._log("本地 GalTransl 服务尚未运行，尝试自动拉起…")
                        self.progressChanged.emit(0.65, "正在启动本地 GalTransl 服务…")
                        ok, msg = self.llama_service.start(cfg, timeout_sec=120)
                        self._log(msg)
                        if not ok:
                            raise RuntimeError(msg)
                    mid = self.llama_service.fetch_model_id()
                    if mid:
                        provider = dict(provider, model=mid)

                zh_cues, failed_count = translate_cues(
                    raw_cues,
                    provider=provider,
                    extra_info=self.extra_info,
                    cancel_event=self._cancel,
                    on_log=self._log,
                    on_progress=lambda f, txt: self.progressChanged.emit(0.66 + f * 0.28, txt),
                )
                zh_srt = write_srt(task_out_dir / f"{stem}-zh.srt", zh_cues)
                zh_srt_str = str(zh_srt)
                primary_srt = zh_srt_str
                outputs = dict(meta["outputs"])  # type: ignore[arg-type]
                outputs["zh_srt"] = zh_srt.name
                meta["outputs"] = outputs
                meta["failed_translations"] = failed_count
                self._log(f"译文已保存：{zh_srt.name}（失败回退 {failed_count} 句）")

                if self.output_mode == "bilingual":
                    bi_cues = merge_bilingual(raw_cues, zh_cues, zh_first=True)
                    bi_srt = write_srt(task_out_dir / f"{stem}-bilingual.srt", bi_cues)
                    bilingual_srt_str = str(bi_srt)
                    primary_srt = bilingual_srt_str
                    outputs["bilingual_srt"] = bi_srt.name
                    meta["outputs"] = outputs
                    self._log(f"双语字幕已保存：{bi_srt.name}")
            else:
                self._log("仅识别模式：已跳过翻译阶段")

            if self._cancel.is_set():
                meta["status"] = "cancelled"
                write_task_metadata(task_out_dir, meta)
                self.cancelled.emit()
                return

            # Step 3: Done
            stage = "export"
            meta["status"] = "completed"
            outputs = dict(meta["outputs"])  # type: ignore[arg-type]
            outputs["primary_srt"] = Path(primary_srt).name
            meta["outputs"] = outputs
            write_task_metadata(task_out_dir, meta)

            self.stepChanged.emit(3, "导出完成")
            self.progressChanged.emit(1.0, f"全部完成，共 {len(raw_cues)} 句字幕")
            self.cfg_store.add_recent_task(
                {
                    "task_id": task_id,
                    "output_dir": str(task_out_dir),
                    "title": title or media.stem,
                    "media_path": str(media),
                    "srt_path": primary_srt,
                    "is_audio": is_audio,
                    "cue_count": len(raw_cues),
                    "media_mode": self.media_mode,
                    "source": sanitize_source_for_metadata(self.source),
                },
                autosave=False,
            )
            self.cfg_store.set("last_video", str(media), autosave=False)
            self.cfg_store.set("last_srt", primary_srt, autosave=True)

            elapsed = time.monotonic() - t0
            self.finishedOk.emit(
                TaskResult(
                    video_path=str(media),
                    raw_srt=str(raw_srt),
                    zh_srt=zh_srt_str,
                    bilingual_srt=bilingual_srt_str,
                    primary_srt=primary_srt,
                    cue_count=len(raw_cues),
                    elapsed_sec=elapsed,
                    failed_translations=failed_count,
                    output_dir=str(task_out_dir),
                    is_audio=is_audio,
                    title=title or media.stem,
                    task_id=task_id,
                )
            )
        except InterruptedError:
            if task_out_dir is not None:
                try:
                    meta["status"] = "cancelled"
                    write_task_metadata(task_out_dir, meta)
                except Exception:
                    pass
            self._log("任务已取消")
            self.cancelled.emit()
        except Exception as exc:
            err = classify_task_error(stage, exc)
            if task_out_dir is not None:
                try:
                    meta["status"] = "failed"
                    meta["error_stage"] = err["stage"]
                    meta["error_code"] = err["code"]
                    meta["error"] = err["message"]
                    write_task_metadata(task_out_dir, meta)
                except Exception:
                    pass
            self._log(f"错误 [{err['stage']}/{err['code']}]：{err['message']}")
            self.failed.emit(err["message"])
        finally:
            if wav_path and wav_path.is_file():
                try:
                    wav_path.unlink()
                except Exception:
                    pass
