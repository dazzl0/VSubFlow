"""Transcribe page: flat open canvas, video/audio mode toggle, web audio sniffer, recent tasks."""
from __future__ import annotations

import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CheckBox,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    StrongBodyLabel,
    TitleLabel,
)

from ...core.config import ConfigStore
from ...core.pipeline import TaskResult
from ..theme import (
    StatusDot,
    attach_hover_tip,
    build_window_qss,
    make_divider,
    make_info_tip,
    style_seg_button,
    tokens,
)

_AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".opus", ".wma")

_LANG_ITEMS = [
    ("日语 (ja)", "ja"),
    ("英语 (en)", "en"),
    ("韩语 (ko)", "ko"),
    ("中文 (zh)", "zh"),
    ("自动检测", "auto"),
]

_MODE_ITEMS = [
    ("双语字幕 (中+原)", "bilingual"),
    ("仅中文字幕", "zh-only"),
    ("仅识别原文", "raw-only"),
]

_ASR_ITEMS = [
    ("均衡 (small · 推荐)", "small"),
    ("标准 (base · 最快)", "base"),
    ("高精 (medium)", "medium"),
    ("旗舰 (large-v3-turbo)", "large-v3-turbo"),
]

_VIDEO_STEPS = ["获取视频", "语音识别", "字幕翻译", "导出完成"]
_AUDIO_STEPS = ["获取音频", "语音识别", "字幕翻译", "导出完成"]


class _SniffWorker(QThread):
    finishedOk = Signal(list)
    failed = Signal(str)

    def __init__(self, url: str, parent=None) -> None:
        super().__init__(parent)
        self._url = url

    def run(self) -> None:
        try:
            from ...core.audio_scraper import sniff_web_audio

            items = sniff_web_audio(self._url)
            self.finishedOk.emit(items)
        except Exception as exc:
            self.failed.emit(str(exc))


_DETACHED_SNIFF_WORKERS: set[QThread] = set()


def _detach_sniff_worker(worker: QThread | None) -> None:
    """Safely detach a running sniff QThread so Cancel/Escape never destroys an active thread."""
    if worker is None:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for sig_name in ("finishedOk", "failed"):
            sig = getattr(worker, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect()
                except Exception:
                    pass
    if worker.isRunning():
        worker.setParent(None)
        _DETACHED_SNIFF_WORKERS.add(worker)
        worker.finished.connect(lambda _w=worker: (_DETACHED_SNIFF_WORKERS.discard(_w), _w.deleteLater()))
    else:
        worker.deleteLater()


class WebAudioSnifferDialog(QDialog):
    """Modal dialog that sniffs direct/embedded audio tracks from a webpage URL."""

    def __init__(self, initial_url: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("嗅探网页音频")
        self.setMinimumSize(620, 420)
        self.setStyleSheet(build_window_qss())

        self._worker: _SniffWorker | None = None
        self._items: list[Any] = []
        self.selected_url: str = ""
        self.start_immediately: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        hdr = QHBoxLayout()
        trow = QHBoxLayout()
        trow.setSpacing(8)
        t = StrongBodyLabel("网页音频嗅探器")
        t.setStyleSheet("font-size: 16px; font-weight: 700;")
        trow.addWidget(t)
        trow.addWidget(
            make_info_tip("解析网页中的 <audio> / <source> / og:audio / JSON-LD / 内联直链与 HLS (.m3u8) 音轨")
        )
        trow.addStretch(1)
        hdr.addLayout(trow, 1)
        self.status_dot = StatusDot("等待输入", "neutral")
        hdr.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(hdr)

        url_row = QHBoxLayout()
        url_row.setSpacing(8)
        self.url_edit = LineEdit()
        self.url_edit.setPlaceholderText("粘贴任意含音频的网页链接或音频直链（.mp3 / .m4a / .m3u8）…")
        self.url_edit.setText(initial_url.strip())
        self.url_edit.setClearButtonEnabled(True)
        self.url_edit.setMinimumHeight(38)
        self.url_edit.returnPressed.connect(self._run_sniff)
        url_row.addWidget(self.url_edit, 1)

        self.btn_sniff = PrimaryPushButton(FluentIcon.SEARCH, "开始嗅探")
        self.btn_sniff.setMinimumHeight(38)
        self.btn_sniff.clicked.connect(self._run_sniff)
        url_row.addWidget(self.btn_sniff)
        root.addLayout(url_row)

        root.addWidget(make_divider())

        self.result_lbl = QLabel("发现的音轨")
        self.result_lbl.setProperty("role", "section")
        root.addWidget(self.result_lbl)

        self.track_list = QListWidget()
        self.track_list.setMinimumHeight(180)
        self.track_list.currentRowChanged.connect(self._sync_action_state)
        self.track_list.itemDoubleClicked.connect(lambda _it: self._accept_with(start=False))
        root.addWidget(self.track_list, 1)

        self.msg_lbl = QLabel("")
        self.msg_lbl.setProperty("role", "muted")
        self.msg_lbl.setWordWrap(True)
        root.addWidget(self.msg_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        btn_cancel = PushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        self.btn_fill = PushButton("填入链接")
        self.btn_fill.setEnabled(False)
        self.btn_fill.clicked.connect(lambda: self._accept_with(start=False))
        self.btn_fill_start = PrimaryPushButton(FluentIcon.PLAY_SOLID, "填入并立即转写")
        self.btn_fill_start.setEnabled(False)
        self.btn_fill_start.clicked.connect(lambda: self._accept_with(start=True))
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(self.btn_fill)
        btn_row.addWidget(self.btn_fill_start)
        root.addLayout(btn_row)

        if initial_url.strip():
            self._run_sniff()

    def _run_sniff(self) -> None:
        url = self.url_edit.text().strip()
        if not url:
            self.msg_lbl.setText("请先输入网页或音频链接")
            self.status_dot.set_status("需要链接", "warn")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self.track_list.clear()
        self._items = []
        self._sync_action_state()
        self.btn_sniff.setEnabled(False)
        self.status_dot.set_status("正在嗅探…", "info")
        self.msg_lbl.setText("正在请求页面并扫描音频资源…")

        w = _SniffWorker(url, self)
        w.finishedOk.connect(self._on_done)
        w.failed.connect(self._on_failed)
        self._worker = w
        w.start()

    def _on_done(self, items: list[Any]) -> None:
        self.btn_sniff.setEnabled(True)
        self._items = list(items or [])
        self.track_list.clear()
        if not self._items:
            self.status_dot.set_status("未发现音轨", "warn")
            self.msg_lbl.setText("该页面未解析到直接音频地址；若是视频网站（B站/YouTube等），可直接关闭并使用「开始生成」，程序会自动通过 yt-dlp 提取音频。")
            self._sync_action_state()
            return

        self.status_dot.set_status(f"发现 {len(self._items)} 条音轨", "ok")
        self.msg_lbl.setText("选择一条音轨后点击「填入链接」或「填入并立即转写」（双击可快速填入）")
        for it in self._items:
            title = getattr(it, "title", "") or "未命名音频"
            ext = (getattr(it, "ext", "") or "audio").upper().lstrip(".")
            src_type = getattr(it, "source_type", "") or "webpage"
            url = getattr(it, "url", "")
            short_url = url if len(url) <= 92 else f"{url[:60]}…{url[-28:]}"
            row_txt = f"[{ext} · {src_type}]  {title}\n{short_url}"
            lwi = QListWidgetItem(row_txt)
            lwi.setData(Qt.ItemDataRole.UserRole, url)
            self.track_list.addItem(lwi)
        self.track_list.setCurrentRow(0)
        self._sync_action_state()

    def _on_failed(self, err: str) -> None:
        self.btn_sniff.setEnabled(True)
        self.status_dot.set_status("嗅探失败", "err")
        self.msg_lbl.setText(f"嗅探出错：{err}")
        self._sync_action_state()

    def _sync_action_state(self) -> None:
        has_sel = self.track_list.currentRow() >= 0 and len(self._items) > 0
        self.btn_fill.setEnabled(has_sel)
        self.btn_fill_start.setEnabled(has_sel)

    def _accept_with(self, start: bool) -> None:
        item = self.track_list.currentItem()
        if item is None:
            return
        self.selected_url = str(item.data(Qt.ItemDataRole.UserRole) or "")
        self.start_immediately = bool(start)
        if self.selected_url:
            self.accept()

    def done(self, result: int) -> None:
        _detach_sniff_worker(self._worker)
        self._worker = None
        super().done(result)

    def closeEvent(self, event) -> None:
        _detach_sniff_worker(self._worker)
        self._worker = None
        super().closeEvent(event)


class TranscribePage(ScrollArea):
    """Flat, open-canvas primary workflow page (zero nested CardWidgets)."""

    startRequested = Signal(dict)
    cancelRequested = Signal()
    playResultRequested = Signal(str, str)
    overlayOnlyRequested = Signal(str)
    exportRequested = Signal(str, str)
    burnVideoRequested = Signal(str, str)
    recentOpenRequested = Signal(str, str, bool)  # (media_path, srt_path, overlay_only)

    def __init__(self, cfg_store: ConfigStore, parent=None) -> None:
        super().__init__(parent)
        self.cfg_store = cfg_store
        self._last_result: TaskResult | None = None
        self._running = False
        self._current_step = -1
        self._media_mode: str = str(cfg_store.get("media_mode", "video") or "video")
        if self._media_mode not in ("video", "audio"):
            self._media_mode = "video"

        self.setObjectName("TranscribePage")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.enableTransparentBackground()
        self.setAcceptDrops(True)

        container = QWidget()
        container.setObjectName("VSubFlatPage")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(20)

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        hdr.addWidget(TitleLabel("转写工作台"))
        hdr.addWidget(
            make_info_tip("粘贴视频或网页音频链接，或直接拖入本地音视频文件，一键完成语音识别、字幕翻译与成片导出"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        hdr.addStretch(1)

        self.state_dot = StatusDot("就绪", "ok")
        hdr.addWidget(self.state_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(hdr)

        # ── Input section (directly on canvas) ──
        input_sec = QVBoxLayout()
        input_sec.setSpacing(14)

        # Mode segmented bar + Sniff Web Audio action
        mode_hdr = QHBoxLayout()
        mode_hdr.setSpacing(10)

        seg_frame = QFrame()
        seg_frame.setObjectName("VSubSegGroup")
        seg_l = QHBoxLayout(seg_frame)
        seg_l.setContentsMargins(3, 3, 3, 3)
        seg_l.setSpacing(3)

        self.btn_mode_video = PushButton(FluentIcon.VIDEO, "视频转写")
        self.btn_mode_video.setProperty("role", "seg")
        self.btn_mode_video.clicked.connect(lambda: self.set_media_mode("video"))
        seg_l.addWidget(self.btn_mode_video)

        self.btn_mode_audio = PushButton(FluentIcon.MUSIC, "音频 / 网页音频爬取")
        self.btn_mode_audio.setProperty("role", "seg")
        self.btn_mode_audio.clicked.connect(lambda: self.set_media_mode("audio"))
        seg_l.addWidget(self.btn_mode_audio)
        mode_hdr.addWidget(seg_frame)

        mode_hdr.addStretch(1)

        self.btn_sniff = PushButton(FluentIcon.SEARCH, "嗅探网页音频")
        attach_hover_tip(self.btn_sniff, "从任意网页解析嵌入音频、播客直链或 HLS (.m3u8) 音轨")
        self.btn_sniff.clicked.connect(self._open_sniffer_dialog)
        mode_hdr.addWidget(self.btn_sniff)
        input_sec.addLayout(mode_hdr)

        input_row = QHBoxLayout()
        input_row.setSpacing(10)
        self.url_edit = LineEdit()
        self.url_edit.setClearButtonEnabled(True)
        self.url_edit.setMinimumHeight(40)
        input_row.addWidget(self.url_edit, 1)

        self.btn_pick = PushButton(FluentIcon.FOLDER, "选择文件")
        self.btn_pick.setMinimumHeight(40)
        self.btn_pick.clicked.connect(self._pick_local_file)
        input_row.addWidget(self.btn_pick)

        self.btn_start = PrimaryPushButton(FluentIcon.PLAY_SOLID, "开始生成")
        self.btn_start.setMinimumHeight(40)
        self.btn_start.setMinimumWidth(118)
        self.btn_start.clicked.connect(self._emit_start)
        input_row.addWidget(self.btn_start)

        self.btn_cancel = PushButton(FluentIcon.CLOSE, "取消")
        self.btn_cancel.setMinimumHeight(40)
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self.cancelRequested.emit)
        input_row.addWidget(self.btn_cancel)
        input_sec.addLayout(input_row)

        opt_row = QHBoxLayout()
        opt_row.setSpacing(16)

        def _make_opt(label_text: str, widget: QWidget) -> QVBoxLayout:
            col = QVBoxLayout()
            col.setSpacing(6)
            lb = QLabel(label_text)
            lb.setProperty("role", "muted")
            col.addWidget(lb)
            col.addWidget(widget)
            return col

        self.lang_combo = ComboBox()
        for label, val in _LANG_ITEMS:
            self.lang_combo.addItem(label, userData=val)
        self._select_combo(self.lang_combo, str(cfg_store.get("language", "ja")))
        opt_row.addLayout(_make_opt("源语言", self.lang_combo), 1)

        self.mode_combo = ComboBox()
        for label, val in _MODE_ITEMS:
            self.mode_combo.addItem(label, userData=val)
        self._select_combo(self.mode_combo, str(cfg_store.get("output_mode", "bilingual")))
        opt_row.addLayout(_make_opt("字幕模式", self.mode_combo), 1)

        self.asr_combo = ComboBox()
        for label, val in _ASR_ITEMS:
            self.asr_combo.addItem(label, userData=val)
        self._select_combo(self.asr_combo, str(cfg_store.get("asr_model", "small")))
        opt_row.addLayout(_make_opt("识别精度 (Whisper)", self.asr_combo), 1)
        input_sec.addLayout(opt_row)

        ctx_row = QHBoxLayout()
        ctx_row.setSpacing(14)
        self.extra_edit = LineEdit()
        self.extra_edit.setPlaceholderText("可选背景信息：主播名、角色名、歌手名或术语（有助于提升识别与翻译准确度）")
        self.extra_edit.setText(str(cfg_store.get("extra_info", "")))
        self.extra_edit.setMinimumHeight(36)
        ctx_row.addWidget(self.extra_edit, 1)

        self.chk_reuse = CheckBox("复用已下载媒体")
        self.chk_reuse.setChecked(bool(cfg_store.get("reuse_video", True)))
        attach_hover_tip(self.chk_reuse, "相同链接优先复用本地缓存文件，避免重复下载")
        ctx_row.addWidget(self.chk_reuse)
        input_sec.addLayout(ctx_row)

        root.addLayout(input_sec)
        root.addWidget(make_divider())

        # ── Inline 4-Step Progress Breadcrumb (zero pill boxes) ──
        prog_sec = QVBoxLayout()
        prog_sec.setSpacing(12)

        steps_row = QHBoxLayout()
        steps_row.setSpacing(10)
        self._step_labels: list[QLabel] = []
        self._step_seps: list[QLabel] = []
        for idx, name in enumerate(_VIDEO_STEPS):
            lb = QLabel(f"{idx + 1}. {name}")
            self._step_labels.append(lb)
            steps_row.addWidget(lb)
            if idx < len(_VIDEO_STEPS) - 1:
                sep = QLabel("›")
                sep.setProperty("role", "subtle")
                self._step_seps.append(sep)
                steps_row.addWidget(sep)
        steps_row.addStretch(1)
        self.prog_label = QLabel("等待任务")
        self.prog_label.setProperty("role", "muted")
        steps_row.addWidget(self.prog_label)
        prog_sec.addLayout(steps_row)

        self.prog_bar = ProgressBar()
        self.prog_bar.setRange(0, 1000)
        self.prog_bar.setValue(0)
        prog_sec.addWidget(self.prog_bar)

        root.addLayout(prog_sec)

        # ── Result Banner (hidden until a task completes) ──
        self.result_bar = QFrame()
        self.result_bar.setObjectName("VSubResultBar")
        self.result_bar.setVisible(False)
        rl = QVBoxLayout(self.result_bar)
        rl.setContentsMargins(18, 14, 18, 14)
        rl.setSpacing(10)

        rtop = QHBoxLayout()
        self.res_title = StrongBodyLabel("")
        rtop.addWidget(self.res_title, 1)
        self.res_dot = StatusDot("已完成", "ok")
        rtop.addWidget(self.res_dot)
        rl.addLayout(rtop)

        self.res_meta = QLabel("")
        self.res_meta.setProperty("role", "muted")
        self.res_meta.setWordWrap(True)
        rl.addWidget(self.res_meta)

        ract = QHBoxLayout()
        ract.setSpacing(8)
        self.btn_res_play = PrimaryPushButton(FluentIcon.EDIT, "编辑样式并导出")
        self.btn_res_play.clicked.connect(self._on_res_play)
        ract.addWidget(self.btn_res_play)

        self.btn_res_export = PushButton(FluentIcon.SHARE, "导出成片 / 字幕")
        self.btn_res_export.clicked.connect(self._on_res_export)
        ract.addWidget(self.btn_res_export)
        # Backwards-compatible alias
        self.btn_res_burn = self.btn_res_export

        self.btn_res_overlay = PushButton(FluentIcon.LAYOUT, "独立悬浮窗")
        self.btn_res_overlay.clicked.connect(self._on_res_overlay)
        ract.addWidget(self.btn_res_overlay)

        self.btn_res_dir = PushButton(FluentIcon.FOLDER_ADD, "打开输出目录")
        self.btn_res_dir.clicked.connect(self._open_output_dir)
        ract.addWidget(self.btn_res_dir)
        ract.addStretch(1)
        rl.addLayout(ract)
        root.addWidget(self.result_bar)

        # ── Recent Tasks Strip (flat hairline rows, hidden when empty) ──
        self.recent_section = QWidget()
        self.recent_section.setVisible(False)
        rec_l = QVBoxLayout(self.recent_section)
        rec_l.setContentsMargins(0, 0, 0, 0)
        rec_l.setSpacing(8)
        rec_l.addWidget(make_divider())

        rec_hdr = QHBoxLayout()
        rec_t = QLabel("最近任务")
        rec_t.setProperty("role", "section")
        rec_hdr.addWidget(rec_t)
        rec_hdr.addStretch(1)
        self.recent_count_lbl = QLabel("")
        self.recent_count_lbl.setProperty("role", "subtle")
        rec_hdr.addWidget(self.recent_count_lbl)
        rec_l.addLayout(rec_hdr)

        self.recent_rows_box = QVBoxLayout()
        self.recent_rows_box.setContentsMargins(0, 0, 0, 0)
        self.recent_rows_box.setSpacing(0)
        rec_l.addLayout(self.recent_rows_box)
        root.addWidget(self.recent_section)

        root.addWidget(make_divider())

        # ── Collapsible Log Section (collapsed by default for clean canvas) ──
        log_sec = QVBoxLayout()
        log_sec.setSpacing(10)

        lhdr = QHBoxLayout()
        self.btn_log_toggle = PushButton("▸ 展开运行日志")
        self.btn_log_toggle.setProperty("role", "link")
        self.btn_log_toggle.clicked.connect(self._toggle_log)
        lhdr.addWidget(self.btn_log_toggle)
        lhdr.addStretch(1)
        self.btn_log_clear = PushButton("清空日志")
        self.btn_log_clear.setProperty("role", "link")
        self.btn_log_clear.setVisible(False)
        self.btn_log_clear.clicked.connect(lambda: self.log_edit.clear())
        lhdr.addWidget(self.btn_log_clear)
        self.btn_open_out = PushButton("打开输出目录")
        self.btn_open_out.setProperty("role", "link")
        self.btn_open_out.clicked.connect(self._open_output_dir)
        lhdr.addWidget(self.btn_open_out)
        log_sec.addLayout(lhdr)

        self.log_edit = PlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMinimumHeight(180)
        self.log_edit.setMaximumHeight(280)
        self.log_edit.setVisible(False)
        self.log_edit.setPlaceholderText("任务开始后，这里会实时显示下载、识别进度与翻译详情…")
        log_sec.addWidget(self.log_edit)
        root.addLayout(log_sec)

        root.addStretch(1)
        self.set_media_mode(self._media_mode, save=False)
        self._paint_steps()
        self.refresh_recent_tasks()

    # ────────────────── Mode & Sniffer ──────────────────

    @property
    def media_mode(self) -> str:
        return self._media_mode

    def set_media_mode(self, mode: str, save: bool = True) -> None:
        m = "audio" if str(mode).strip().lower() == "audio" else "video"
        self._media_mode = m
        self._paint_mode_buttons()

        if m == "audio":
            self.url_edit.setPlaceholderText(
                "粘贴网页链接（自动爬取音频）、音频直链 (.mp3/.m4a/.m3u8) 或拖入本地音频文件…"
            )
            steps = _AUDIO_STEPS
        else:
            self.url_edit.setPlaceholderText(
                "粘贴 B站 / YouTube / X 视频链接，或直接将本地 mp4 / mkv / mp3 / m4a 拖到这里…"
            )
            steps = _VIDEO_STEPS
        for i, name in enumerate(steps):
            if i < len(self._step_labels):
                self._step_labels[i].setText(f"{i + 1}. {name}")
        if save:
            self.cfg_store.set("media_mode", m, autosave=True)

    def _paint_mode_buttons(self) -> None:
        style_seg_button(self.btn_mode_video, self._media_mode == "video")
        style_seg_button(self.btn_mode_audio, self._media_mode == "audio")

    def _open_sniffer_dialog(self) -> None:
        cur = self.url_edit.text().strip()
        initial = cur if cur.lower().startswith(("http://", "https://")) else ""
        dlg = WebAudioSnifferDialog(initial_url=initial, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_url:
            self.set_media_mode("audio")
            self.url_edit.setText(dlg.selected_url)
            if dlg.start_immediately:
                self._emit_start()

    # ────────────────── Drag & Drop / File Picker ──────────────────

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._running:
            event.ignore()
            return
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if self._running:
            event.ignore()
            return
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self._on_file_dropped(local)
                event.acceptProposedAction()
                return
        super().dropEvent(event)

    def _paint_steps(self) -> None:
        t = tokens()
        for i, lb in enumerate(self._step_labels):
            if i < self._current_step:
                lb.setStyleSheet(f"color: {t['ok']}; font-size: 13px; font-weight: 600; background: transparent;")
            elif i == self._current_step:
                lb.setStyleSheet(f"color: {t['accent']}; font-size: 13px; font-weight: 700; background: transparent;")
            else:
                lb.setStyleSheet(f"color: {t['text_muted']}; font-size: 13px; font-weight: 500; background: transparent;")

    def refresh_theme(self) -> None:
        self._paint_mode_buttons()
        self._paint_steps()
        self.state_dot.refresh_theme()
        self.res_dot.refresh_theme()

    @staticmethod
    def _select_combo(combo: ComboBox, value: str) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return

    @staticmethod
    def _is_audio_path(path: str) -> bool:
        return Path(path).suffix.lower() in _AUDIO_EXTS

    def _pick_local_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择本地视频或音频文件",
            "",
            "音视频文件 (*.mp4 *.mkv *.webm *.mov *.avi *.mp3 *.m4a *.wav *.flac *.ogg *.aac *.opus *.wma);;"
            "纯音频文件 (*.mp3 *.m4a *.wav *.flac *.ogg *.aac *.opus *.wma);;所有文件 (*.*)",
        )
        if path:
            self.url_edit.setText(path)
            if self._is_audio_path(path):
                self.set_media_mode("audio")

    def _on_file_dropped(self, path: str) -> None:
        self.url_edit.setText(path)
        if self._is_audio_path(path):
            self.set_media_mode("audio")
        InfoBar.info("已载入文件", Path(path).name, duration=2000, position=InfoBarPosition.TOP, parent=self)

    def _emit_start(self) -> None:
        src = self.url_edit.text().strip()
        if not src:
            InfoBar.warning(
                "请输入音视频源",
                "请粘贴视频/网页音频链接或选择本地文件",
                duration=2500,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        payload = {
            "source": src,
            "media_mode": self._media_mode,
            "language": self.lang_combo.currentData() or "ja",
            "output_mode": self.mode_combo.currentData() or "bilingual",
            "asr_model": self.asr_combo.currentData() or "small",
            "extra_info": self.extra_edit.text().strip(),
            "reuse_video": self.chk_reuse.isChecked(),
        }
        self.cfg_store.set("media_mode", payload["media_mode"], autosave=False)
        self.cfg_store.set("language", payload["language"], autosave=False)
        self.cfg_store.set("output_mode", payload["output_mode"], autosave=False)
        self.cfg_store.set("asr_model", payload["asr_model"], autosave=False)
        self.cfg_store.set("extra_info", payload["extra_info"], autosave=False)
        self.cfg_store.set("reuse_video", payload["reuse_video"], autosave=True)
        self.startRequested.emit(payload)

    # ────────────────── Progress & Results ──────────────────

    def set_running(self, running: bool) -> None:
        self._running = running
        self.btn_start.setVisible(not running)
        self.btn_cancel.setVisible(running)
        self.btn_pick.setEnabled(not running)
        self.btn_sniff.setEnabled(not running)
        self.btn_mode_video.setEnabled(not running)
        self.btn_mode_audio.setEnabled(not running)
        self.url_edit.setEnabled(not running)
        if running:
            self.state_dot.set_status("运行中", "info")
            self.prog_bar.setValue(10)
            self._current_step = 0
            self._paint_steps()
        else:
            self.state_dot.set_status("就绪", "ok")

    def set_step(self, step_idx: int, label: str) -> None:
        self._current_step = step_idx
        self._paint_steps()
        self.prog_label.setText(label)

    def set_progress(self, frac: float, label: str) -> None:
        self.prog_bar.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        if label:
            self.prog_label.setText(label)

    def append_log(self, text: str) -> None:
        self.log_edit.appendPlainText(text)
        sb = self.log_edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def show_result(self, res: TaskResult) -> None:
        self._last_result = res
        self.set_step(4, f"完成 · {res.cue_count} 句")
        self.prog_bar.setValue(1000)
        self.state_dot.set_status("已完成", "ok")

        self.result_bar.setVisible(True)
        is_audio = bool(getattr(res, "is_audio", False)) or self._is_audio_path(res.video_path)
        title = getattr(res, "title", "") or Path(res.primary_srt).name
        tag = "[音频] " if is_audio else ""
        self.res_title.setText(f"{tag}{title}")
        if res.failed_translations > 0:
            self.res_dot.set_status(f"完成 (回退{res.failed_translations}句)", "warn")
        else:
            self.res_dot.set_status("已完成", "ok")

        files = [Path(p).name for p in (res.bilingual_srt, res.zh_srt, res.raw_srt) if p]
        self.res_meta.setText(
            f"字幕数：{res.cue_count} 句   ·   耗时：{res.elapsed_sec:.1f}s   ·   输出：{' / '.join(files)}\n"
            f"目录：{res.output_dir}"
        )
        has_media = bool(res.video_path and Path(res.video_path).is_file())
        self.btn_res_export.setEnabled(has_media or bool(res.primary_srt and Path(res.primary_srt).is_file()))
        self.refresh_recent_tasks()

    def show_error(self, msg: str) -> None:
        self.state_dot.set_status("失败", "err")
        self.prog_label.setText(msg[:42])
        self._set_log_visible(True)
        InfoBar.error("任务失败", msg, duration=5000, position=InfoBarPosition.TOP, parent=self)

    # ────────────────── Recent Tasks Strip ──────────────────

    def refresh_recent_tasks(self) -> None:
        while self.recent_rows_box.count():
            item = self.recent_rows_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        getter = getattr(self.cfg_store, "recent_tasks", None)
        tasks = list(getter()[:5]) if callable(getter) else []
        if not tasks:
            self.recent_section.setVisible(False)
            return

        self.recent_section.setVisible(True)
        self.recent_count_lbl.setText(f"最近 {len(tasks)} 条")

        for entry in tasks:
            if not isinstance(entry, dict):
                continue
            media = str(entry.get("media_path") or entry.get("video_path") or "")
            srt = str(entry.get("srt_path") or entry.get("primary_srt") or "")
            is_audio = bool(entry.get("is_audio", False)) or (bool(media) and self._is_audio_path(media))
            title = str(entry.get("title") or (Path(media).name if media else Path(srt).name) or "未命名任务")
            cues = int(entry.get("cue_count") or 0)
            ts = self._format_recent_timestamp(entry.get("timestamp") or entry.get("time"))

            row = QFrame()
            row.setObjectName("VSubRecentRow")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(6, 7, 4, 7)
            rl.setSpacing(10)

            badge = QLabel("音频" if is_audio else "视频")
            badge.setProperty("role", "badge")
            rl.addWidget(badge)

            name_lbl = QLabel(title)
            name_lbl.setToolTip(media or srt)
            rl.addWidget(name_lbl, 1)

            meta_parts = []
            if cues > 0:
                meta_parts.append(f"{cues} 句")
            if ts:
                meta_parts.append(ts)
            if meta_parts:
                meta_lbl = QLabel(" · ".join(meta_parts))
                meta_lbl.setProperty("role", "subtle")
                rl.addWidget(meta_lbl)

            btn_open = PushButton("打开播放")
            btn_open.setProperty("role", "link")
            btn_open.clicked.connect(
                lambda _c=False, m=media, s=srt: self.recentOpenRequested.emit(m, s, False)
            )
            rl.addWidget(btn_open)

            btn_ov = PushButton("开悬浮窗")
            btn_ov.setProperty("role", "link")
            btn_ov.clicked.connect(
                lambda _c=False, m=media, s=srt: self.recentOpenRequested.emit(m, s, True)
            )
            rl.addWidget(btn_ov)

            self.recent_rows_box.addWidget(row)

    # ────────────────── Logs & Result Actions ──────────────────

    @staticmethod
    def _format_recent_timestamp(raw: Any) -> str:
        if raw is None or raw == "":
            return ""
        if isinstance(raw, (int, float)):
            try:
                return datetime.fromtimestamp(float(raw)).strftime("%m-%d %H:%M")
            except (OSError, OverflowError, ValueError):
                return ""
        s = str(raw).strip()
        if s.isdigit():
            try:
                return datetime.fromtimestamp(float(s)).strftime("%m-%d %H:%M")
            except (OSError, OverflowError, ValueError):
                return ""
        return s

    def _set_log_visible(self, vis: bool) -> None:
        self.log_edit.setVisible(vis)
        self.btn_log_clear.setVisible(vis)
        self.btn_log_toggle.setText("▾ 收起运行日志" if vis else "▸ 展开运行日志")

    def _toggle_log(self) -> None:
        self._set_log_visible(not self.log_edit.isVisible())

    def _on_res_play(self) -> None:
        if self._last_result:
            self.playResultRequested.emit(self._last_result.video_path, self._last_result.primary_srt)

    def _on_res_overlay(self) -> None:
        if self._last_result:
            self.overlayOnlyRequested.emit(self._last_result.primary_srt)

    def _on_res_export(self) -> None:
        if self._last_result:
            self.exportRequested.emit(self._last_result.video_path, self._last_result.primary_srt)

    def _open_output_dir(self) -> None:
        target = self._last_result.output_dir if self._last_result else str(self.cfg_store.output_dir())
        if os.name == "nt" and Path(target).exists():
            os.startfile(target)  # type: ignore[attr-defined]
