"""QThread pipeline orchestrating Download/Sniff -> ASR -> Translate -> Export."""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from .asr import transcribe_audio
from .audio_scraper import download_direct_audio, is_audio_file, sniff_web_audio
from .config import ConfigStore, register_active_task, unregister_active_task
from .downloader import (
    download_audio_only,
    download_video,
    extract_audio_wav,
    is_url,
    probe_media_info,
)
from .glossary import GlossaryStore
from .llama_service import LlamaService
from .srt import Cue, merge_bilingual, parse_srt, write_srt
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
from .translation_state import (
    CueTranslationRecord,
    STATE_FILENAME,
    STATUS_FAILED,
    STATUS_OK,
    TranslationState,
    compute_timeline_fingerprint,
    compute_translation_status,
    save_translation_state,
)
from .translator import (
    retranslate_selected_cues,
    select_translation_protocol,
    translate_cues,
    translate_cues_detailed,
)

_ORIG_TRANSLATE_CUES = translate_cues


def _safe_stem(name: str) -> str:
    return safe_stem(name)


def _safe_model_label(provider: dict[str, Any]) -> str:
    name = str(provider.get("name") or provider.get("id") or "unknown").strip()
    model = str(provider.get("model") or "").strip()
    return f"{name} / {model}" if model else name


def _load_selected_glossary(cfg_store: ConfigStore, glossary_id: str):
    gid = (glossary_id or "").strip()
    if not gid:
        return None
    try:
        store = GlossaryStore(cfg_store.glossaries_path())
        g = store.get(gid)
        if g is not None and g.enabled:
            return g
    except Exception:
        pass
    return None


def _prepare_provider(
    cfg_store: ConfigStore,
    llama_service: LlamaService | None,
    *,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("任务已取消")
    provider = cfg_store.get_provider()
    if not provider:
        raise RuntimeError("未找到可用的翻译模型供应商，请在「模型」页配置")

    if provider.get("kind") == "local":
        if llama_service is None:
            raise RuntimeError("本地 GalTransl 服务尚未初始化")
        if not llama_service.probe(timeout=1.0):
            if on_log:
                on_log("本地 GalTransl 服务尚未运行，尝试自动拉起…")
            if on_progress:
                on_progress(0.05, "正在启动本地 GalTransl 服务…")
            ok, msg = llama_service.start(cfg_store.data, timeout_sec=120, cancel_event=cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("任务已取消")
            if on_log:
                on_log(msg)
            if not ok:
                raise RuntimeError(msg)
        mid = llama_service.fetch_model_id()
        if mid:
            provider = dict(provider, model=mid)
    return dict(provider)


def _run_translation_stage(
    raw_cues: list[Cue],
    *,
    task_out_dir: Path,
    stem: str,
    task_id: str,
    parent_task_id: str,
    task_type: str,
    output_mode: str,
    cfg_store: ConfigStore,
    llama_service: LlamaService | None,
    extra_info: str,
    glossary_id: str,
    context_window: int,
    context_include_zh: bool,
    translation_protocol: str,
    cancel_event: threading.Event,
    on_log: Callable[[str], None],
    on_progress: Callable[[float, str], None],
    raw_srt_name: str = "",
) -> dict[str, Any]:
    """Shared translation execution stage used by TranscribeWorker and RetranslateWorker."""
    provider = _prepare_provider(
        cfg_store,
        llama_service,
        cancel_event=cancel_event,
        on_log=on_log,
        on_progress=on_progress,
    )
    glossary = _load_selected_glossary(cfg_store, glossary_id)
    eff_proto = select_translation_protocol(provider, translation_protocol)
    model_label = _safe_model_label(provider)

    if translate_cues is not _ORIG_TRANSLATE_CUES:
        zh_cues, failed_count = translate_cues(
            raw_cues,
            provider=provider,
            extra_info=extra_info,
            cancel_event=cancel_event,
            on_log=on_log,
            on_progress=on_progress,
        )
        statuses = {
            i + 1: (STATUS_FAILED if i >= len(raw_cues) - failed_count else STATUS_OK)
            for i in range(len(raw_cues))
        }
        failed_ids = [cid for cid, st in statuses.items() if st == STATUS_FAILED]
    else:
        tr_res = translate_cues_detailed(
            raw_cues,
            provider=provider,
            extra_info=extra_info,
            cancel_event=cancel_event,
            on_log=on_log,
            on_progress=on_progress,
            protocol=eff_proto,
            glossary=glossary,
            context_window=context_window,
            context_include_zh=context_include_zh,
        )
        zh_cues = tr_res.cues
        failed_count = tr_res.failed_count
        failed_ids = list(tr_res.failed_ids)
        statuses = dict(tr_res.cue_statuses)
        eff_proto = tr_res.protocol

    if cancel_event.is_set():
        raise InterruptedError("翻译已取消")

    zh_srt = write_srt(
        task_out_dir / f"{stem}-zh.srt",
        zh_cues,
        cancel_event=cancel_event,
        allow_empty=False,
    )
    zh_srt_str = str(zh_srt)
    primary_srt = zh_srt_str
    outputs: dict[str, str] = {"zh_srt": zh_srt.name}
    bilingual_srt_str = ""
    on_log(f"译文已保存：{zh_srt.name}（失败回退 {failed_count} 句）")

    if output_mode == "bilingual":
        bi_cues = merge_bilingual(raw_cues, zh_cues, zh_first=True)
        bi_srt = write_srt(
            task_out_dir / f"{stem}-bilingual.srt",
            bi_cues,
            cancel_event=cancel_event,
            allow_empty=False,
        )
        bilingual_srt_str = str(bi_srt)
        primary_srt = bilingual_srt_str
        outputs["bilingual_srt"] = bi_srt.name
        on_log(f"双语字幕已保存：{bi_srt.name}")

    records = [
        CueTranslationRecord(
            id=i + 1,
            start=raw_cues[i].start,
            end=raw_cues[i].end,
            orig_text=raw_cues[i].text,
            zh_text=zh_cues[i].text if i < len(zh_cues) else raw_cues[i].text,
            status=statuses.get(i + 1, STATUS_OK),
        )
        for i in range(len(raw_cues))
    ]
    tr_status = compute_translation_status([r.status for r in records])
    out_files: dict[str, str] = {}
    if raw_srt_name:
        out_files["raw"] = Path(raw_srt_name).name
    if outputs.get("zh_srt"):
        out_files["zh"] = Path(outputs["zh_srt"]).name
    if outputs.get("bilingual_srt"):
        out_files["bilingual"] = Path(outputs["bilingual_srt"]).name
    target_role = "zh" if output_mode == "zh-only" else "bilingual"
    state = TranslationState(
        task_id=task_id,
        parent_task_id=parent_task_id,
        task_type=task_type,
        output_mode=output_mode,
        translation_model=model_label,
        translation_protocol=eff_proto,
        glossary_id=glossary.id if glossary else "",
        glossary_name=glossary.name if glossary else "",
        context_window=max(0, int(context_window)),
        failed_cue_ids=failed_ids,
        translation_status=tr_status,
        target_file=Path(primary_srt).name,
        target_role=target_role,
        raw_file=Path(raw_srt_name).name if raw_srt_name else "",
        output_files=out_files,
        timeline_fingerprint=compute_timeline_fingerprint(records),
        cues=records,
    )
    state_p = save_translation_state(
        task_out_dir / STATE_FILENAME,
        state,
        cancel_event=cancel_event,
    )
    outputs["translation_state"] = state_p.name

    return {
        "zh_srt": zh_srt_str,
        "bilingual_srt": bilingual_srt_str,
        "primary_srt": primary_srt,
        "failed_count": failed_count,
        "failed_ids": failed_ids,
        "translation_status": tr_status,
        "translation_model": model_label,
        "translation_protocol": eff_proto,
        "glossary_id": glossary.id if glossary else "",
        "glossary_name": glossary.name if glossary else "",
        "state_path": str(state_p),
        "outputs": outputs,
    }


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
    failed_cue_ids: list[int] = field(default_factory=list)
    task_type: str = "transcribe"
    parent_task_id: str = ""
    translation_status: str = ""
    state_path: str = ""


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
        *,
        glossary_id: str | None = None,
        context_window: int | None = None,
        context_include_zh: bool | None = None,
        translation_protocol: str | None = None,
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
        self.glossary_id = str(cfg_store.get("active_glossary_id", "") if glossary_id is None else glossary_id)
        cw_raw = cfg_store.get("translation_context_window") if context_window is None else context_window
        self.context_window = 4 if cw_raw is None else max(0, int(cw_raw))
        ci_raw = cfg_store.get("translation_context_include_zh") if context_include_zh is None else context_include_zh
        self.context_include_zh = True if ci_raw is None else bool(ci_raw)
        self.translation_protocol = str(
            cfg_store.get("translation_protocol", "auto") if translation_protocol is None else translation_protocol
        )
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
        ckpt_cleaners: list[Callable[[], None]] = []
        stage = "init"
        register_active_task(task_id)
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
                checkpoint_dir=cache_dir / "asr_checkpoints",
                media_identity_path=media,
                clear_checkpoint_on_complete=False,
                on_checkpoint_ready=ckpt_cleaners.append,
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
            # Only delete temporary ASR checkpoint AFTER raw SRT + task.json are durably saved
            for cleaner in ckpt_cleaners:
                try:
                    cleaner()
                except Exception:
                    pass
            ckpt_cleaners.clear()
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
            failed_ids: list[int] = []
            tr_status = "skipped"
            state_path = ""
            meta["task_type"] = "transcribe"
            meta["context_window"] = self.context_window

            if self.output_mode != "raw-only":
                stage = "translate"
                self.stepChanged.emit(2, "字幕翻译")
                self.progressChanged.emit(0.64, "准备翻译服务…")
                tr_out = _run_translation_stage(
                    raw_cues,
                    task_out_dir=task_out_dir,
                    stem=stem,
                    task_id=task_id,
                    parent_task_id="",
                    task_type="transcribe",
                    output_mode=self.output_mode,
                    cfg_store=self.cfg_store,
                    llama_service=self.llama_service,
                    extra_info=self.extra_info,
                    glossary_id=self.glossary_id,
                    context_window=self.context_window,
                    context_include_zh=self.context_include_zh,
                    translation_protocol=self.translation_protocol,
                    cancel_event=self._cancel,
                    on_log=self._log,
                    on_progress=lambda f, txt: self.progressChanged.emit(0.66 + f * 0.28, txt),
                    raw_srt_name=raw_srt.name,
                )
                zh_srt_str = tr_out["zh_srt"]
                bilingual_srt_str = tr_out["bilingual_srt"]
                primary_srt = tr_out["primary_srt"]
                failed_count = tr_out["failed_count"]
                failed_ids = tr_out["failed_ids"]
                tr_status = tr_out["translation_status"]
                state_path = tr_out["state_path"]
                outputs = dict(meta["outputs"])  # type: ignore[arg-type]
                outputs.update(tr_out["outputs"])
                meta["outputs"] = outputs
                meta["failed_translations"] = failed_count
                meta["failed_cue_ids"] = failed_ids
                meta["translation_status"] = tr_status
                meta["translation_model"] = tr_out["translation_model"]
                meta["translation_protocol"] = tr_out["translation_protocol"]
                meta["glossary_id"] = tr_out["glossary_id"]
                meta["glossary_name"] = tr_out["glossary_name"]
            else:
                meta["translation_status"] = "skipped"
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
                    "task_type": "transcribe",
                    "output_dir": str(task_out_dir),
                    "title": title or media.stem,
                    "media_path": str(media),
                    "srt_path": primary_srt,
                    "raw_srt": str(raw_srt),
                    "output_mode": self.output_mode,
                    "is_audio": is_audio,
                    "cue_count": len(raw_cues),
                    "failed_cue_ids": failed_ids,
                    "translation_status": tr_status,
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
                    failed_cue_ids=failed_ids,
                    task_type="transcribe",
                    parent_task_id="",
                    translation_status=tr_status,
                    state_path=state_path,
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
            unregister_active_task(task_id)
            if wav_path and wav_path.is_file():
                try:
                    wav_path.unlink()
                except Exception:
                    pass


class RetranslateWorker(QThread):
    """Translate an existing raw SRT file or history task without download, FFmpeg, or ASR."""

    stepChanged = Signal(int, str)
    progressChanged = Signal(float, str)
    logMessage = Signal(str)
    finishedOk = Signal(object)  # TaskResult
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        raw_srt_path: str,
        cfg_store: ConfigStore,
        llama_service: LlamaService | None,
        output_mode: str = "bilingual",
        extra_info: str = "",
        media_path: str = "",
        title: str = "",
        task_type: str = "retranslate",
        parent_task_id: str = "",
        *,
        glossary_id: str | None = None,
        context_window: int | None = None,
        context_include_zh: bool | None = None,
        translation_protocol: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.raw_srt_path = (raw_srt_path or "").strip()
        self.cfg_store = cfg_store
        self.llama_service = llama_service
        self.output_mode = "zh-only" if (output_mode or "").strip().lower() == "zh-only" else "bilingual"
        self.extra_info = (extra_info or "").strip()
        self.media_path = (media_path or "").strip()
        self.title = (title or "").strip()
        self.task_type = task_type if task_type in ("retranslate", "srt_translate") else "retranslate"
        self.parent_task_id = (parent_task_id or "").strip()
        self.glossary_id = str(cfg_store.get("active_glossary_id", "") if glossary_id is None else glossary_id)
        cw_raw = cfg_store.get("translation_context_window") if context_window is None else context_window
        self.context_window = 4 if cw_raw is None else max(0, int(cw_raw))
        ci_raw = cfg_store.get("translation_context_include_zh") if context_include_zh is None else context_include_zh
        self.context_include_zh = True if ci_raw is None else bool(ci_raw)
        self.translation_protocol = str(
            cfg_store.get("translation_protocol", "auto") if translation_protocol is None else translation_protocol
        )
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _log(self, msg: str) -> None:
        self.logMessage.emit(sanitize_text_for_display(str(msg)))

    def run(self) -> None:
        t0 = time.monotonic()
        created_at = int(time.time())
        task_id = generate_task_id()
        task_out_dir: Path | None = None
        stage = "init"
        meta: dict[str, object] = {
            "task_id": task_id,
            "task_type": self.task_type,
            "parent_task_id": self.parent_task_id,
            "source": "",
            "title": "",
            "media_mode": "srt",
            "is_audio": False,
            "language": "",
            "asr_model": "",
            "output_mode": self.output_mode,
            "context_window": self.context_window,
            "status": "running",
            "created_at": created_at,
            "cue_count": 0,
            "failed_translations": 0,
            "failed_cue_ids": [],
            "translation_status": "running",
            "outputs": {},
        }
        try:
            src_srt = Path(self.raw_srt_path) if self.raw_srt_path else None
            if src_srt is None or not src_srt.is_file():
                raise RuntimeError("未找到原文字幕文件，无法执行重译")

            meta["source"] = sanitize_source_for_metadata(str(src_srt))
            raw_cues = parse_srt(src_srt)
            if not raw_cues:
                raise RuntimeError("字幕文件为空或不包含有效时间轴字幕")

            raw_stem = src_srt.stem
            if raw_stem.lower().endswith("-raw"):
                raw_stem = raw_stem[:-4]
            display_title = self.title or raw_stem or src_srt.stem
            stem = _safe_stem(display_title)
            meta["title"] = display_title
            meta["cue_count"] = len(raw_cues)

            out_root = self.cfg_store.output_dir()
            task_id, task_out_dir = create_task_output_dir(out_root, stem, task_id=task_id)
            meta["task_id"] = task_id

            # Preserve exact original cues inside the new isolated task directory
            raw_copy = write_srt(
                task_out_dir / f"{stem}-raw.srt",
                raw_cues,
                cancel_event=self._cancel,
                allow_empty=False,
            )
            meta["outputs"] = {"raw_srt": raw_copy.name}
            write_task_metadata(task_out_dir, meta)
            self._log(f"已读取原文字幕 {len(raw_cues)} 句 -> 新任务目录 {task_out_dir.name}")

            stage = "translate"
            self.stepChanged.emit(2, "字幕翻译")
            self.progressChanged.emit(0.10, "准备翻译服务…")
            tr_out = _run_translation_stage(
                raw_cues,
                task_out_dir=task_out_dir,
                stem=stem,
                task_id=task_id,
                parent_task_id=self.parent_task_id,
                task_type=self.task_type,
                output_mode=self.output_mode,
                cfg_store=self.cfg_store,
                llama_service=self.llama_service,
                extra_info=self.extra_info,
                glossary_id=self.glossary_id,
                context_window=self.context_window,
                context_include_zh=self.context_include_zh,
                translation_protocol=self.translation_protocol,
                cancel_event=self._cancel,
                on_log=self._log,
                on_progress=lambda f, txt: self.progressChanged.emit(0.12 + f * 0.85, txt),
                raw_srt_name=raw_copy.name,
            )

            outputs = dict(meta["outputs"])  # type: ignore[arg-type]
            outputs.update(tr_out["outputs"])
            outputs["primary_srt"] = Path(tr_out["primary_srt"]).name
            meta["outputs"] = outputs
            meta["failed_translations"] = tr_out["failed_count"]
            meta["failed_cue_ids"] = tr_out["failed_ids"]
            meta["translation_status"] = tr_out["translation_status"]
            meta["translation_model"] = tr_out["translation_model"]
            meta["translation_protocol"] = tr_out["translation_protocol"]
            meta["glossary_id"] = tr_out["glossary_id"]
            meta["glossary_name"] = tr_out["glossary_name"]
            meta["status"] = "completed"
            stage = "export"
            write_task_metadata(task_out_dir, meta)

            media_valid = self.media_path if (self.media_path and Path(self.media_path).is_file()) else ""
            is_audio = bool(media_valid and is_audio_file(media_valid))
            self.cfg_store.add_recent_task(
                {
                    "task_id": task_id,
                    "task_type": self.task_type,
                    "parent_task_id": self.parent_task_id,
                    "output_dir": str(task_out_dir),
                    "title": display_title,
                    "media_path": media_valid,
                    "srt_path": tr_out["primary_srt"],
                    "raw_srt": str(raw_copy),
                    "output_mode": self.output_mode,
                    "is_audio": is_audio,
                    "cue_count": len(raw_cues),
                    "failed_cue_ids": tr_out["failed_ids"],
                    "translation_status": tr_out["translation_status"],
                    "media_mode": "audio" if is_audio else "video",
                    "source": sanitize_source_for_metadata(str(src_srt)),
                },
                autosave=False,
            )
            self.cfg_store.set("last_srt", tr_out["primary_srt"], autosave=True)

            self.stepChanged.emit(3, "导出完成")
            self.progressChanged.emit(1.0, f"翻译完成，共 {len(raw_cues)} 句字幕")
            elapsed = time.monotonic() - t0
            self.finishedOk.emit(
                TaskResult(
                    video_path=media_valid,
                    raw_srt=str(raw_copy),
                    zh_srt=tr_out["zh_srt"],
                    bilingual_srt=tr_out["bilingual_srt"],
                    primary_srt=tr_out["primary_srt"],
                    cue_count=len(raw_cues),
                    elapsed_sec=elapsed,
                    failed_translations=tr_out["failed_count"],
                    output_dir=str(task_out_dir),
                    is_audio=is_audio,
                    title=display_title,
                    task_id=task_id,
                    failed_cue_ids=tr_out["failed_ids"],
                    task_type=self.task_type,
                    parent_task_id=self.parent_task_id,
                    translation_status=tr_out["translation_status"],
                    state_path=tr_out["state_path"],
                )
            )
        except InterruptedError:
            if task_out_dir is not None:
                try:
                    meta["status"] = "cancelled"
                    meta["translation_status"] = "cancelled"
                    write_task_metadata(task_out_dir, meta)
                except Exception:
                    pass
            self._log("翻译任务已取消")
            self.cancelled.emit()
        except Exception as exc:
            err = classify_task_error(stage, exc)
            if task_out_dir is not None:
                try:
                    meta["status"] = "failed"
                    meta["translation_status"] = "failed"
                    meta["error_stage"] = err["stage"]
                    meta["error_code"] = err["code"]
                    meta["error"] = err["message"]
                    write_task_metadata(task_out_dir, meta)
                except Exception:
                    pass
            self._log(f"错误 [{err['stage']}/{err['code']}]：{err['message']}")
            self.failed.emit(err["message"])


class PartialRetranslateWorker(QThread):
    """Retranslate only selected cue IDs (all failed cues or a single manually chosen cue)."""

    progressChanged = Signal(float, str)
    logMessage = Signal(str)
    finishedOk = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        orig_cues: list[Cue],
        current_zh: list[str],
        target_ids: list[int],
        cfg_store: ConfigStore,
        llama_service: LlamaService | None,
        extra_info: str = "",
        glossary_id: str | None = None,
        context_window: int | None = None,
        context_include_zh: bool | None = None,
        translation_protocol: str | None = None,
        request_context: dict[str, Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.orig_cues = list(orig_cues)
        self.current_zh = list(current_zh)
        self.target_ids = list(target_ids)
        self.cfg_store = cfg_store
        self.llama_service = llama_service
        self.extra_info = (extra_info or "").strip()
        self.glossary_id = str(cfg_store.get("active_glossary_id", "") if glossary_id is None else glossary_id)
        cw_raw = cfg_store.get("translation_context_window") if context_window is None else context_window
        self.context_window = 4 if cw_raw is None else max(0, int(cw_raw))
        ci_raw = cfg_store.get("translation_context_include_zh") if context_include_zh is None else context_include_zh
        self.context_include_zh = True if ci_raw is None else bool(ci_raw)
        self.translation_protocol = str(
            cfg_store.get("translation_protocol", "auto") if translation_protocol is None else translation_protocol
        )
        self.request_context = dict(request_context) if isinstance(request_context, dict) else {}
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def _log(self, msg: str) -> None:
        self.logMessage.emit(sanitize_text_for_display(str(msg)))

    def run(self) -> None:
        terminal_emitted = False
        try:
            if self._cancel.is_set():
                raise InterruptedError("局部重译已取消")
            provider = _prepare_provider(
                self.cfg_store,
                self.llama_service,
                cancel_event=self._cancel,
                on_log=self._log,
                on_progress=self.progressChanged.emit,
            )
            if self._cancel.is_set():
                raise InterruptedError("局部重译已取消")
            glossary = _load_selected_glossary(self.cfg_store, self.glossary_id)
            res = retranslate_selected_cues(
                self.orig_cues,
                self.current_zh,
                self.target_ids,
                provider,
                extra_info=self.extra_info,
                glossary=glossary,
                context_window=self.context_window,
                context_include_zh=self.context_include_zh,
                protocol=self.translation_protocol,
                cancel_event=self._cancel,
                on_log=self._log,
                on_progress=self.progressChanged.emit,
            )
            if self._cancel.is_set():
                raise InterruptedError("局部重译已取消")

            # Only deliver cues that ACTUALLY succeeded; never submit replacements for failed/review IDs
            updated_zh = {
                cid: res.cues[cid - 1].text
                for cid, st in res.cue_statuses.items()
                if st == STATUS_OK
            }
            ok_statuses = {cid: STATUS_OK for cid in updated_zh}
            payload = {
                "updated_zh": updated_zh,
                "statuses": ok_statuses,
                "attempt_statuses": dict(res.cue_statuses),
                "failed_ids": list(res.failed_ids),
                "review_ids": list(getattr(res, "review_ids", []) or []),
                "request_context": dict(self.request_context),
                "translation_model": _safe_model_label(provider),
                "translation_protocol": res.protocol,
            }
            if self._cancel.is_set():
                raise InterruptedError("局部重译已取消")
            terminal_emitted = True
            self.finishedOk.emit(payload)
        except InterruptedError:
            if not terminal_emitted:
                terminal_emitted = True
                self._log("局部重译已取消")
                self.cancelled.emit()
        except Exception as exc:
            if self._cancel.is_set():
                if not terminal_emitted:
                    terminal_emitted = True
                    self._log("局部重译已取消")
                    self.cancelled.emit()
                return
            if not terminal_emitted:
                terminal_emitted = True
                err = classify_task_error("translate", exc)
                self._log(f"错误 [{err['stage']}/{err['code']}]：{err['message']}")
                self.failed.emit(err["message"])
