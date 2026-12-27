"""Main FluentWindow connecting all 5 pages, TranscribeWorker, LlamaService, and SubtitleOverlay."""
from __future__ import annotations

import threading
import warnings
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QMessageBox
from qfluentwidgets import (
    FluentIcon,
    FluentWindow,
    InfoBar,
    InfoBarPosition,
    NavigationItemPosition,
    qconfig,
)

from ..core.config import ConfigStore
from ..core.downloader import burn_subtitles
from ..core.file_ops import paths_refer_to_same_file
from ..core.llama_service import LlamaService
from ..core.pipeline import PartialRetranslateWorker, RetranslateWorker, TaskResult, TranscribeWorker
from ..core.task_store import resolve_task_raw_srt
from ..core.tools import find_ffmpeg
from .overlay import SubtitleOverlay
from .pages.model_page import ModelPage
from .pages.overlay_page import OverlayPage
from .pages.player_page import PlayerPage
from .pages.settings_page import SettingsPage
from .pages.transcribe_page import TranscribePage
from .theme import StatusDot, build_window_qss, load_app_icon, tokens

# Exact field mapping when syncing PlayerPage on-video style -> Desktop SubtitleOverlay
# Deliberately excludes overlay-only geometry/behavior fields (x, y, locked, width, showLock, etc.)
_VIDEO_TO_OVERLAY_DIRECT_KEYS = (
    "fontFamily",
    "fontWeight",
    "fontSize",
    "color",
    "outlineColor",
    "outlineWidth",
    "shadow",
    "bgColor",
    "bgAlpha",
    "bgTransparent",
    "align",
    "bilingualMode",
    "radius",
)


class _BurnWorker(QThread):
    finishedOk = Signal(str)
    failed = Signal(str)
    logMessage = Signal(str)

    def __init__(
        self,
        video_path: str,
        srt_path: str,
        out_path: str,
        ffmpeg_path: str,
        style: dict[str, Any] | None = None,
        soft_sub: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video = video_path
        self._srt = srt_path
        self._out = out_path
        self._ffmpeg = ffmpeg_path
        self._style = dict(style) if isinstance(style, dict) else None
        self._soft_sub = bool(soft_sub)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            res = burn_subtitles(
                Path(self._video),
                Path(self._srt),
                Path(self._out),
                ffmpeg_path=self._ffmpeg,
                style=self._style,
                soft_sub=self._soft_sub,
                cancel_event=self._cancel,
                on_log=self.logMessage.emit,
            )
            self.finishedOk.emit(str(res))
        except InterruptedError:
            self.logMessage.emit("字幕压制已取消")
        except Exception as exc:
            self.failed.emit(str(exc))


_ORPHANED_THREADS: set[QThread] = set()


def _shutdown_or_detach_thread(worker: QThread | None, wait_ms: int = 2500) -> None:
    """Cancel and wait for a QThread; disconnect business signals & detach safely on timeout."""
    if worker is None:
        return
    try:
        if not worker.isRunning():
            return
        cancel_fn = getattr(worker, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()
        if worker.wait(wait_ms):
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for sig_name in ("stepChanged", "progressChanged", "logMessage", "finishedOk", "failed", "cancelled"):
                sig = getattr(worker, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except Exception:
                        pass
        worker.setParent(None)
        _ORPHANED_THREADS.add(worker)
        worker.finished.connect(lambda _w=worker: (_ORPHANED_THREADS.discard(_w), _w.deleteLater()))
    except Exception:
        pass


class MainWindow(FluentWindow):
    """VSubFlow main desktop window."""

    def __init__(self, cfg_store: ConfigStore | None = None) -> None:
        super().__init__()
        self.cfg_store = cfg_store or ConfigStore()
        self.llama_service = LlamaService(port=int(self.cfg_store.get("llama_port") or 8124))
        self._worker: TranscribeWorker | None = None
        self._partial_worker: PartialRetranslateWorker | None = None
        self._detached_partial_workers: set[PartialRetranslateWorker] = set()
        self._burn_worker: _BurnWorker | None = None
        self._closing = False

        self.setWindowTitle("VSubFlow")
        icon = load_app_icon(64)
        if not icon.isNull():
            self.setWindowIcon(icon)
        self.setMicaEffectEnabled(False)
        self.resize(1180, 760)
        self.setMinimumSize(QSize(920, 620))

        # Remove top-left back arrow (←) and place VSubFlow logo + title cleanly at top-left
        self.navigationInterface.setReturnButtonVisible(False)
        self.navigationInterface.panel.setReturnButtonVisible(False)
        self.navigationInterface.panel.vBoxLayout.setContentsMargins(0, 50, 0, 5)
        self._setup_top_left_brand(icon)

        # Shared desktop floating subtitle overlay
        self.overlay = SubtitleOverlay(style=self.cfg_store.overlay)
        self.overlay.set_offset_ms(int(self.cfg_store.get("subtitle_offset_ms") or 0))
        self.overlay.styleChanged.connect(self._on_overlay_style_from_window)
        self.overlay.visibilityChanged.connect(self._on_overlay_visibility_changed)

        # Build the 5 pages
        self.transcribe_page = TranscribePage(self.cfg_store, self)
        self.player_page = PlayerPage(self.cfg_store, self)
        self.overlay_page = OverlayPage(self.cfg_store, self)
        self.model_page = ModelPage(self.cfg_store, self.llama_service, self)
        self.settings_page = SettingsPage(self.cfg_store, self)

        # Share ONE SubtitleIndex between PlayerPage and SubtitleOverlay so inline edits sync live
        self.overlay.set_subtitle_index(self.player_page.index)

        # Navigation rail
        self.addSubInterface(self.transcribe_page, FluentIcon.MICROPHONE, "转写")
        self.addSubInterface(self.player_page, FluentIcon.PLAY, "播放器")
        self.addSubInterface(self.overlay_page, FluentIcon.LAYOUT, "悬浮窗")
        self.addSubInterface(self.model_page, FluentIcon.ROBOT, "模型")
        self.addSubInterface(
            self.settings_page,
            FluentIcon.SETTING,
            "设置",
            position=NavigationItemPosition.BOTTOM,
        )

        # Disable slide/popup stacked animation so page switches are instant (0 frame drops)
        self.stackedWidget.setAnimationEnabled(False)

        # Apply unified flat, high-contrast theme stylesheet and sync on live theme switches
        self._reapply_qss()
        qconfig.themeChanged.connect(self._reapply_qss)

        # Connect shared controller logic
        self._wire_signals()

        # Restore last loaded subtitle/video gently (without autoplaying)
        last_srt = str(self.cfg_store.get("last_srt") or "")
        last_vid = str(self.cfg_store.get("last_video") or "")
        if last_vid and Path(last_vid).is_file():
            self.player_page.load_video(last_vid, autoplay=False)
        if last_srt and Path(last_srt).is_file():
            self.player_page.load_srt(last_srt)

        # Optional auto-start local GalTransl server
        if bool(self.cfg_store.get("auto_start_llama", False)):
            threading.Thread(
                target=lambda: self.llama_service.start(self.cfg_store.data, timeout_sec=120),
                daemon=True,
            ).start()

    def _setup_top_left_brand(self, icon) -> None:
        tb = self.titleBar
        tb.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.navigationInterface.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        tb.hBoxLayout.setContentsMargins(14, 0, 0, 0)
        tb.hBoxLayout.setSpacing(8)
        if hasattr(tb, "iconLabel"):
            tb.iconLabel.setFixedSize(22, 22)
            tb.iconLabel.setScaledContents(True)
            if not icon.isNull():
                tb.iconLabel.setPixmap(icon.pixmap(44, 44))
        if hasattr(tb, "titleLabel"):
            tb.titleLabel.setText("VSubFlow")
            tb.titleLabel.adjustSize()
        tb.move(0, 0)
        tb.resize(self.width(), tb.height())
        tb.raise_()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if hasattr(self, "titleBar"):
            self.titleBar.move(0, 0)
            self.titleBar.resize(self.width(), self.titleBar.height())

    def _reapply_qss(self, *_args) -> None:
        if self._closing:
            return
        self.setStyleSheet(build_window_qss())
        self._refresh_page_themes()
        # Re-run after qfluentwidgets.StyleSheetManager finishes re-applying Fluent button QSS
        QTimer.singleShot(0, self._refresh_page_themes)

    def _refresh_page_themes(self) -> None:
        if self._closing:
            return
        for dot in self.findChildren(StatusDot):
            dot.refresh_theme()
        if hasattr(self, "transcribe_page"):
            self.transcribe_page.refresh_theme()
        if hasattr(self, "player_page") and hasattr(self.player_page, "refresh_theme"):
            self.player_page.refresh_theme()
        if hasattr(self, "model_page") and hasattr(self.model_page, "refresh_theme"):
            self.model_page.refresh_theme()
        if hasattr(self, "overlay_page") and hasattr(self.overlay_page, "preview"):
            self.overlay_page.preview.update()
        if hasattr(self, "navigationInterface"):
            t = tokens()
            self.navigationInterface.setStyleSheet(
                f"NavigationInterface {{ background-color: {t['sidebar']}; border-right: 1px solid {t['divider']}; }}"
            )
            self.navigationInterface.panel.setStyleSheet(
                f"NavigationPanel {{ background-color: {t['sidebar']}; border-right: 1px solid {t['divider']}; }}"
                f"NavigationPanel[menu=true] {{ background-color: {t['sidebar']}; border-right: 1px solid {t['border']}; }}"
            )
            self.navigationInterface.update()
            self.navigationInterface.repaint()
        if hasattr(self, "titleBar"):
            t = tokens()
            self.titleBar.setStyleSheet(
                f"FluentTitleBar {{ background-color: {t['sidebar']}; border-bottom: 1px solid {t['divider']}; }}"
            )
            if hasattr(self.titleBar, "titleLabel"):
                self.titleBar.titleLabel.setStyleSheet(
                    f"color: {t['text']}; font-size: 13px; font-weight: 700; background: transparent;"
                )
            self.titleBar.update()
            self.titleBar.repaint()
        self.update()

    def _wire_signals(self) -> None:
        # Transcribe workflow
        self.transcribe_page.startRequested.connect(self._start_task)
        self.transcribe_page.cancelRequested.connect(self._cancel_task)
        self.transcribe_page.playResultRequested.connect(self._open_in_player_studio)
        self.transcribe_page.exportRequested.connect(self._open_export_for_result)
        self.transcribe_page.overlayOnlyRequested.connect(self._open_overlay_with_srt)
        self.transcribe_page.burnVideoRequested.connect(self._burn_video)
        self.transcribe_page.recentOpenRequested.connect(self._open_recent_task)
        self.transcribe_page.importSrtTranslateRequested.connect(self._start_srt_translate)
        self.transcribe_page.recentRetranslateRequested.connect(self._retranslate_recent_task)
        self.transcribe_page.retranslateResultRequested.connect(self._retranslate_result)

        # Player -> Overlay sync (shared SubtitleIndex: reloads & edits reflect instantaneously)
        self.player_page.overlayToggleRequested.connect(self._toggle_overlay)
        self.player_page.openStyleRequested.connect(lambda: self.switchTo(self.overlay_page))
        self.player_page.subtitleLoaded.connect(lambda _p: self.overlay.set_subtitle_index(self.player_page.index))
        self.player_page.cuesEdited.connect(lambda: self.overlay.sync_time(self.player_page.current_time_sec()))
        self.player_page.offsetChanged.connect(self.overlay.set_offset_ms)
        self.player_page.timeSynced.connect(self._sync_overlay_time)
        self.player_page.partialRetranslateRequested.connect(self._start_partial_retranslate)
        self.player_page.documentContextChanged.connect(self._on_player_document_changed)
        self.player_page.taskSummaryChanged.connect(lambda _tid: self.transcribe_page.refresh_recent_tasks())
        if hasattr(self.player_page, "syncStyleToOverlayRequested"):
            self.player_page.syncStyleToOverlayRequested.connect(self._sync_video_style_to_overlay)

        # Overlay studio -> Real overlay
        self.overlay_page.styleChanged.connect(lambda patch: self.overlay.apply_style(patch, emit=False))
        self.overlay_page.toggleOverlayRequested.connect(self._toggle_overlay)
        self.overlay_page.toggleLockRequested.connect(lambda: self.overlay.set_locked(not self.overlay.is_locked, emit=True))
        self.overlay_page.resetPosRequested.connect(self.overlay.reset_position)

        # Settings -> quick demo & mode sync
        self.settings_page.loadDemoRequested.connect(self._play_and_overlay)
        if hasattr(self.settings_page, "mediaModeChanged"):
            self.settings_page.mediaModeChanged.connect(
                lambda m: self.transcribe_page.set_media_mode(m, save=False)
            )
        self.stackedWidget.currentChanged.connect(self._on_page_changed)

    def _on_page_changed(self, _idx: int) -> None:
        if self.stackedWidget.currentWidget() is self.settings_page:
            self.settings_page.refresh_export_defaults()

    # ────────────────── Transcribe Actions ──────────────────

    def _start_task(self, payload: dict) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.transcribe_page.set_running(True)
        mode_tag = "音频 / 网页音频" if payload.get("media_mode") == "audio" else "视频"
        self.transcribe_page.append_log(f"──────── 开始新任务（{mode_tag}模式）────────")
        w = TranscribeWorker(
            source=payload["source"],
            cfg_store=self.cfg_store,
            llama_service=self.llama_service,
            language=payload["language"],
            asr_model=payload["asr_model"],
            output_mode=payload["output_mode"],
            extra_info=payload["extra_info"],
            reuse_video=payload["reuse_video"],
            media_mode=payload.get("media_mode", "video"),
            glossary_id=payload.get("glossary_id"),
            context_window=payload.get("context_window"),
            context_include_zh=payload.get("context_include_zh"),
            translation_protocol=payload.get("translation_protocol"),
            parent=self,
        )
        w.stepChanged.connect(self.transcribe_page.set_step)
        w.progressChanged.connect(self.transcribe_page.set_progress)
        w.logMessage.connect(self.transcribe_page.append_log)
        w.finishedOk.connect(self._on_task_done)
        w.failed.connect(self._on_task_failed)
        w.cancelled.connect(self._on_task_cancelled)
        self._worker = w
        w.start()

    def _launch_retranslate_worker(
        self,
        raw_srt_path: str,
        *,
        output_mode: str = "bilingual",
        extra_info: str = "",
        media_path: str = "",
        title: str = "",
        task_type: str = "retranslate",
        parent_task_id: str = "",
        glossary_id: str | None = None,
        context_window: int | None = None,
        context_include_zh: bool | None = None,
        translation_protocol: str | None = None,
    ) -> None:
        if self._worker is not None and self._worker.isRunning():
            InfoBar.warning("任务运行中", "请等待当前任务完成或先取消", duration=2500, position=InfoBarPosition.TOP, parent=self)
            return
        self.transcribe_page.set_running(True)
        tag = "导入字幕翻译" if task_type == "srt_translate" else "历史任务重译"
        self.transcribe_page.append_log(f"──────── 开始{tag} ────────")
        w = RetranslateWorker(
            raw_srt_path=raw_srt_path,
            cfg_store=self.cfg_store,
            llama_service=self.llama_service,
            output_mode=output_mode,
            extra_info=extra_info,
            media_path=media_path,
            title=title,
            task_type=task_type,
            parent_task_id=parent_task_id,
            glossary_id=glossary_id,
            context_window=context_window,
            context_include_zh=context_include_zh,
            translation_protocol=translation_protocol,
            parent=self,
        )
        w.stepChanged.connect(self.transcribe_page.set_step)
        w.progressChanged.connect(self.transcribe_page.set_progress)
        w.logMessage.connect(self.transcribe_page.append_log)
        w.finishedOk.connect(self._on_task_done)
        w.failed.connect(self._on_task_failed)
        w.cancelled.connect(self._on_task_cancelled)
        self._worker = w
        w.start()

    def _start_srt_translate(self, payload: dict[str, Any]) -> None:
        srt_path = str(payload.get("raw_srt_path") or "").strip()
        if not srt_path or not Path(srt_path).is_file():
            InfoBar.error("未找到字幕", "请选择有效的 .srt 字幕文件", duration=3500, position=InfoBarPosition.TOP, parent=self)
            return
        self._launch_retranslate_worker(
            srt_path,
            output_mode=str(payload.get("output_mode") or "bilingual"),
            extra_info=str(payload.get("extra_info") or ""),
            task_type="srt_translate",
            glossary_id=payload.get("glossary_id"),
            context_window=payload.get("context_window"),
            context_include_zh=payload.get("context_include_zh"),
            translation_protocol=payload.get("translation_protocol"),
        )

    def _retranslate_recent_task(self, entry: dict[str, Any]) -> None:
        raw_p = resolve_task_raw_srt(entry)
        if raw_p is None:
            InfoBar.error(
                "未找到原文字幕",
                "该历史任务未记录有效的原文字幕路径（为避免误用同名文件，已停止重译）",
                duration=4500,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        adv = self.transcribe_page._current_trans_adv()
        out_mode = str(self.transcribe_page.mode_combo.currentData() or "bilingual")
        if out_mode == "raw-only":
            out_mode = "bilingual"
        self._launch_retranslate_worker(
            str(raw_p),
            output_mode=out_mode,
            extra_info=self.transcribe_page.extra_edit.text().strip(),
            media_path=str(entry.get("media_path") or entry.get("video_path") or ""),
            title=str(entry.get("title") or ""),
            task_type="retranslate",
            parent_task_id=str(entry.get("task_id") or ""),
            **adv,
        )

    def _retranslate_result(self, res: TaskResult) -> None:
        raw_str = str(getattr(res, "raw_srt", "") or "").strip()
        if not raw_str or not Path(raw_str).is_file():
            InfoBar.error("未找到原文字幕", "当前任务结果不包含有效的原文字幕文件", duration=3500, position=InfoBarPosition.TOP, parent=self)
            return
        adv = self.transcribe_page._current_trans_adv()
        out_mode = str(self.transcribe_page.mode_combo.currentData() or "bilingual")
        if out_mode == "raw-only":
            out_mode = "bilingual"
        self._launch_retranslate_worker(
            raw_str,
            output_mode=out_mode,
            extra_info=self.transcribe_page.extra_edit.text().strip(),
            media_path=str(getattr(res, "video_path", "") or ""),
            title=str(getattr(res, "title", "") or ""),
            task_type="retranslate",
            parent_task_id=str(getattr(res, "task_id", "") or ""),
            **adv,
        )

    def _on_player_document_changed(self, _doc_id: int) -> None:
        pw = self._partial_worker
        if pw is None:
            return
        if pw.isRunning():
            pw.cancel()
            self._detached_partial_workers.add(pw)
            pw.finished.connect(lambda _w=pw: self._detached_partial_workers.discard(_w))
            self.player_page.set_partial_retranslate_running(False)
            InfoBar.info("已中止旧重译", "字幕文件已切换，正在后台忽略旧的重译结果", duration=2400, position=InfoBarPosition.TOP, parent=self)
        self._partial_worker = None

    def _start_partial_retranslate(self, req: dict[str, Any]) -> None:
        if self._partial_worker is not None and self._partial_worker.isRunning():
            InfoBar.warning("正在重译", "请等待当前局部重译完成", duration=2200, position=InfoBarPosition.TOP, parent=self)
            return
        target_ids = list(req.get("target_ids") or [])
        if not target_ids:
            return
        ctx = dict(req.get("request_context") or {})
        ok, reason = self.player_page.validate_partial_request(ctx)
        if not ok:
            InfoBar.warning("无法发起局部重译", reason, duration=3000, position=InfoBarPosition.TOP, parent=self)
            return
        self.player_page.set_partial_retranslate_running(True)
        adv = self.transcribe_page._current_trans_adv()
        pw = PartialRetranslateWorker(
            orig_cues=list(req.get("orig_cues") or []),
            current_zh=list(req.get("current_zh") or []),
            target_ids=target_ids,
            cfg_store=self.cfg_store,
            llama_service=self.llama_service,
            extra_info=self.transcribe_page.extra_edit.text().strip(),
            request_context=ctx,
            **adv,
            parent=self,
        )
        pw.logMessage.connect(self.transcribe_page.append_log)
        pw.finishedOk.connect(lambda res, _w=pw: self._on_partial_done(_w, res))
        pw.failed.connect(lambda msg, _w=pw: self._on_partial_failed(_w, msg))
        pw.cancelled.connect(lambda _w=pw: self._on_partial_cancelled(_w))
        self._partial_worker = pw
        pw.start()
        InfoBar.info("开始局部重译", f"正在重译 {len(target_ids)} 句字幕…", duration=2200, position=InfoBarPosition.TOP, parent=self)

    def _on_partial_done(self, worker: PartialRetranslateWorker, result: dict[str, Any]) -> None:
        is_current = worker is self._partial_worker
        if is_current:
            self._partial_worker = None
            self.player_page.set_partial_retranslate_running(False)
        if worker.is_cancelled():
            return
        ctx = result.get("request_context") or worker.request_context
        ok, reason = self.player_page.validate_partial_request(ctx)
        if not ok:
            if not self._closing:
                InfoBar.info("已丢弃过期结果", reason, duration=2800, position=InfoBarPosition.TOP, parent=self)
            return
        changed = self.player_page.apply_partial_retranslation(result)
        summary = dict(getattr(self.player_page, "last_partial_summary", {}) or {})
        failed_cnt = int(summary.get("failed", len(result.get("failed_ids") or [])))
        review_cnt = int(summary.get("review", len(result.get("review_ids") or [])))
        skipped_cnt = int(summary.get("skipped_edited", 0))
        if summary.get("error"):
            return
        if changed == 0:
            parts = []
            if skipped_cnt:
                parts.append(f"已保护 {skipped_cnt} 句新校对")
            if failed_cnt:
                parts.append(f"{failed_cnt} 句失败")
            if review_cnt:
                parts.append(f"{review_cnt} 句待复核")
            detail = "；".join(parts) if parts else "未应用任何变更"
            InfoBar.warning("未修改原有字幕", f"{detail}（原译文与人工校对已保留）", duration=3500, position=InfoBarPosition.TOP, parent=self)
            return
        parts = [f"已更新 {changed} 句并同步悬浮窗"]
        if skipped_cnt:
            parts.append(f"跳过 {skipped_cnt} 句新校对")
        if failed_cnt:
            parts.append(f"{failed_cnt} 句尝试失败")
        if review_cnt:
            parts.append(f"{review_cnt} 句待复核")
        if failed_cnt or review_cnt or skipped_cnt:
            InfoBar.warning("局部重译完成", "，".join(parts), duration=3800, position=InfoBarPosition.TOP, parent=self)
        else:
            InfoBar.success("局部重译完成", "，".join(parts), duration=3000, position=InfoBarPosition.TOP, parent=self)

    def _on_partial_failed(self, worker: PartialRetranslateWorker, msg: str) -> None:
        if worker is self._partial_worker:
            self._partial_worker = None
            self.player_page.set_partial_retranslate_running(False)
        if worker.is_cancelled() or self._closing:
            return
        InfoBar.error("局部重译失败", msg, duration=4500, position=InfoBarPosition.TOP, parent=self)

    def _on_partial_cancelled(self, worker: PartialRetranslateWorker) -> None:
        if worker is self._partial_worker:
            self._partial_worker = None
            self.player_page.set_partial_retranslate_running(False)
        if self._closing:
            return
        InfoBar.warning("已取消", "局部重译已中止，未修改原有字幕", duration=2200, position=InfoBarPosition.TOP, parent=self)

    def _cancel_task(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def _on_task_done(self, res: TaskResult) -> None:
        if self._closing:
            return
        self.transcribe_page.set_running(False)
        self.transcribe_page.show_result(res)
        self.model_page.refresh_llama_status()
        InfoBar.success(
            "字幕生成完成",
            f"共 {res.cue_count} 句，耗时 {res.elapsed_sec:.1f}s",
            duration=4000,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_task_failed(self, msg: str) -> None:
        if self._closing:
            return
        self.transcribe_page.set_running(False)
        self.transcribe_page.show_error(msg)

    def _on_task_cancelled(self) -> None:
        if self._closing:
            return
        self.transcribe_page.set_running(False)
        self.transcribe_page.set_progress(0.0, "已取消")
        InfoBar.warning("已取消", "当前任务已中止", duration=2500, position=InfoBarPosition.TOP, parent=self)

    # ────────────────── Export & Burn Video ──────────────────

    def _open_export_for_result(self, media_path: str, srt_path: str) -> None:
        if media_path and Path(media_path).is_file():
            self.player_page.load_video(media_path, autoplay=False)
        if srt_path and Path(srt_path).is_file():
            self.player_page.load_srt(srt_path)
        self.switchTo(self.player_page)
        self.player_page.open_export_dialog()

    def _burn_video(self, video_path: str, srt_path: str) -> None:
        if self._burn_worker is not None and self._burn_worker.isRunning():
            InfoBar.warning("正在导出", "请等待当前视频压制完成", duration=2000, position=InfoBarPosition.TOP, parent=self)
            return
        ffmpeg = find_ffmpeg(self.cfg_store.data)
        soft_sub = bool(self.cfg_store.get("burn_soft_sub", False))
        suffix = "-softsub.mp4" if soft_sub else "-subbed.mp4"
        out_dir = self.cfg_store.output_dir()
        out_file = str(out_dir / f"{Path(video_path).stem}{suffix}")
        out_p = Path(out_file)
        if out_p.suffix.lower() != ".mp4":
            InfoBar.error("路径无效", "输出视频扩展名必须为 .mp4", duration=4000, position=InfoBarPosition.TOP, parent=self)
            return
        if paths_refer_to_same_file(video_path, out_p):
            InfoBar.error("路径冲突", "输出路径不能与源视频文件相同", duration=4500, position=InfoBarPosition.TOP, parent=self)
            return
        if out_p.exists():
            ans = QMessageBox.question(
                self,
                "确认覆盖文件",
                f"目标文件已存在：\n{out_p}\n\n是否覆盖？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        bw = _BurnWorker(
            video_path,
            srt_path,
            out_file,
            ffmpeg,
            style=self.cfg_store.video_sub_style,
            soft_sub=soft_sub,
            parent=self,
        )
        bw.logMessage.connect(lambda m: None if self._closing else self.transcribe_page.append_log(m))
        bw.finishedOk.connect(
            lambda p: None if self._closing else InfoBar.success("导出完成", Path(p).name, duration=4500, position=InfoBarPosition.TOP, parent=self)
        )
        bw.failed.connect(
            lambda m: None if self._closing else InfoBar.error("导出失败", m, duration=5000, position=InfoBarPosition.TOP, parent=self)
        )
        self._burn_worker = bw
        bw.start()
        mode_txt = "软字幕封装" if soft_sub else "硬压字幕"
        InfoBar.info("开始导出", f"正在后台使用 FFmpeg 进行{mode_txt}…", duration=2500, position=InfoBarPosition.TOP, parent=self)

    # ────────────────── Recent Tasks ──────────────────

    def _open_recent_task(self, media_path: str, srt_path: str, overlay_only: bool) -> None:
        has_media = bool(media_path and Path(media_path).is_file())
        has_srt = bool(srt_path and Path(srt_path).is_file())
        if overlay_only:
            if not has_srt:
                InfoBar.warning("字幕文件不存在", "该历史任务的字幕文件可能已被移动或删除", duration=3000, position=InfoBarPosition.TOP, parent=self)
                return
            self._open_overlay_with_srt(srt_path)
            return

        if not has_media and not has_srt:
            InfoBar.warning("文件不存在", "该历史任务的音视频与字幕文件均未找到", duration=3000, position=InfoBarPosition.TOP, parent=self)
            return
        self._open_in_player_studio(media_path if has_media else "", srt_path if has_srt else "")

    # ────────────────── Player & Overlay Sync ──────────────────

    def _open_in_player_studio(self, media_path: str, srt_path: str) -> None:
        if media_path and Path(media_path).is_file():
            self.player_page.load_video(media_path, autoplay=False)
        if srt_path and Path(srt_path).is_file():
            self.player_page.load_srt(srt_path)
        self.switchTo(self.player_page)
        if self.overlay.isVisible():
            self.overlay.sync_time(self.player_page.current_time_sec())

    def _play_and_overlay(self, video_path: str, srt_path: str) -> None:
        if video_path and Path(video_path).is_file():
            self.player_page.load_video(video_path, autoplay=False)
        if srt_path and Path(srt_path).is_file():
            self.player_page.load_srt(srt_path)
        self.switchTo(self.player_page)
        self.overlay.show_overlay()
        self.overlay.sync_time(self.player_page.current_time_sec())

    def _open_overlay_with_srt(self, srt_path: str) -> None:
        if srt_path and Path(srt_path).is_file():
            self.player_page.load_srt(srt_path)
        self.overlay.show_overlay()
        self.overlay.set_standalone_time(0.0)
        self.overlay.start_standalone()
        InfoBar.info(
            "独立字幕播放已启动",
            "悬停或右键悬浮窗可暂停、快进退及微调时间偏移",
            duration=3500,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _toggle_overlay(self) -> None:
        opened = self.overlay.toggle_overlay()
        if opened:
            self.overlay.sync_time(self.player_page.current_time_sec())

    def _sync_overlay_time(self, sec: float) -> None:
        if self.overlay.isVisible():
            self.overlay.sync_time(sec)

    def _sync_video_style_to_overlay(self, style_dict: dict[str, Any]) -> None:
        if not isinstance(style_dict, dict):
            return
        patch: dict[str, Any] = {}
        for k in _VIDEO_TO_OVERLAY_DIRECT_KEYS:
            if k in style_dict:
                patch[k] = style_dict[k]
        if "secondaryColor" in style_dict:
            patch["nextColor"] = style_dict["secondaryColor"]
        if "secondaryScale" in style_dict:
            patch["nextScale"] = style_dict["secondaryScale"]
        if not patch:
            return
        self.cfg_store.update_overlay(patch, autosave=True)
        self.overlay.apply_style(patch, emit=False)
        self.overlay_page.sync_from_style(self.cfg_store.overlay)
        InfoBar.success(
            "已同步到桌面悬浮窗",
            "字体、描边、配色、背景与双语模式已应用至悬浮字幕条",
            duration=3000,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_overlay_style_from_window(self, patch: dict) -> None:
        if "subtitle_offset_ms_delta" in patch:
            delta = int(patch.pop("subtitle_offset_ms_delta"))
            new_off = int(self.cfg_store.get("subtitle_offset_ms") or 0) + delta
            self.player_page.set_offset_ms(new_off)
        if patch:
            self.cfg_store.update_overlay(patch, autosave=True)
            self.overlay_page.sync_from_style(self.cfg_store.overlay)

    def _on_overlay_visibility_changed(self, visible: bool) -> None:
        self.player_page.set_overlay_open(visible)
        self.overlay_page.set_overlay_open(visible)

    # ────────────────── Clean Shutdown ──────────────────

    def closeEvent(self, event) -> None:
        self._closing = True
        try:
            qconfig.themeChanged.disconnect(self._reapply_qss)
        except Exception:
            pass
        try:
            self.model_page.shutdown_workers()
        except Exception:
            pass
        try:
            self.player_page.stop_media()
        except Exception:
            pass
        _shutdown_or_detach_thread(self._worker, 2500)
        _shutdown_or_detach_thread(self._partial_worker, 2500)
        for dw in list(self._detached_partial_workers):
            _shutdown_or_detach_thread(dw, 2500)
        self._detached_partial_workers.clear()
        _shutdown_or_detach_thread(self._burn_worker, 2500)
        try:
            self.overlay.hide_overlay()
            self.overlay.close()
        except Exception:
            pass
        try:
            self.llama_service.shutdown()
        except Exception:
            pass
        try:
            self.cfg_store.save()
        except Exception:
            pass
        super().closeEvent(event)
