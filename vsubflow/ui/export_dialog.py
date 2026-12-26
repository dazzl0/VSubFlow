"""Commercial-grade Export Media & Subtitles Dialog for VSubFlow.

Supports hard-burned WYSIWYG styled MP4 (and pure-audio lyric MP4), soft-subbed MP4,
WYSIWYG .ass, standard .srt, synced .lrc, and plain .txt export with live progress,
cancellation, theme-aware styling, and safe thread cleanup.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon,
    LineEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    RadioButton,
    SubtitleLabel,
)

from ..core.config import TMP_DIR, ConfigStore
from ..core.file_ops import paths_refer_to_same_file
from ..core.srt import Cue, write_srt
from ..core.tools import find_ffmpeg
from .theme import attach_hover_tip, build_window_qss, make_divider, make_info_tip, tokens

FORMAT_EXTENSIONS: dict[str, str] = {
    "hard_mp4": ".mp4",
    "soft_mp4": ".mp4",
    "ass": ".ass",
    "srt": ".srt",
    "lrc": ".lrc",
    "txt": ".txt",
}


def _shifted_cues(cues: list[Cue], offset_ms: int) -> list[Cue]:
    if not offset_ms:
        return list(cues)
    shift = offset_ms / 1000.0
    out: list[Cue] = []
    for c in cues:
        s = max(0.0, c.start + shift)
        e = max(s + 0.1, c.end + shift)
        out.append(Cue(start=s, end=e, text=c.text))
    return out


def _open_folder_select(path: Path) -> None:
    try:
        if os.name == "nt" and path.is_file():
            subprocess.Popen(
                ["explorer", "/select,", str(path.resolve())],
                creationflags=0x08000000,
            )
            return
    except Exception:
        pass
    target = path.parent if path.is_file() else path
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))


class _ExportWorker(QThread):
    progressChanged = Signal(float, str)
    logLine = Signal(str)
    finishedOk = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        fmt: str,
        media_path: str,
        cues: list[Cue],
        style: dict[str, Any],
        output_path: str,
        ffmpeg_path: str,
        is_audio: bool,
        crf: int = 20,
        with_timestamps: bool = False,
        title: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._fmt = fmt
        self._media_path = media_path
        self._cues = cues
        self._style = dict(style)
        self._output_path = Path(output_path)
        self._ffmpeg_path = ffmpeg_path
        self._is_audio = bool(is_audio)
        self._crf = int(crf)
        self._with_timestamps = bool(with_timestamps)
        self._title = title
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        temp_srt: Path | None = None
        try:
            if self._cancel.is_set():
                raise InterruptedError("导出已取消")
            if self._media_path and paths_refer_to_same_file(self._output_path, self._media_path):
                raise RuntimeError("输出路径不能与源媒体文件相同")
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            fmt = self._fmt

            if fmt == "srt":
                self.progressChanged.emit(0.4, "正在写入 SRT 字幕…")
                res = write_srt(
                    self._output_path,
                    self._cues,
                    cancel_event=self._cancel,
                    allow_empty=False,
                )
                self.progressChanged.emit(1.0, "SRT 字幕导出完成")
                self.finishedOk.emit(str(res))
                return

            if fmt == "lrc":
                from ..core.ass_export import write_lrc
                self.progressChanged.emit(0.4, "正在写入 LRC 歌词…")
                res = write_lrc(
                    self._output_path,
                    self._cues,
                    cancel_event=self._cancel,
                    allow_empty=False,
                )
                self.progressChanged.emit(1.0, "LRC 歌词导出完成")
                self.finishedOk.emit(str(res))
                return

            if fmt == "txt":
                from ..core.ass_export import write_txt
                self.progressChanged.emit(0.4, "正在写入纯文本…")
                res = write_txt(
                    self._output_path,
                    self._cues,
                    with_timestamps=self._with_timestamps,
                    cancel_event=self._cancel,
                    allow_empty=False,
                )
                self.progressChanged.emit(1.0, "纯文本导出完成")
                self.finishedOk.emit(str(res))
                return

            if fmt == "ass":
                from ..core.ass_export import write_ass
                self.progressChanged.emit(0.25, "正在生成 WYSIWYG 样式字幕 (.ass)…")
                if self._cancel.is_set():
                    raise InterruptedError("导出已取消")
                play_x, play_y = 1920, 1080
                if self._media_path and Path(self._media_path).is_file() and self._ffmpeg_path and not self._is_audio:
                    try:
                        from ..core.downloader import probe_media_info
                        info = probe_media_info(Path(self._media_path), self._ffmpeg_path)
                        if info.get("width", 0) > 0 and info.get("height", 0) > 0:
                            play_x = int(info["width"])
                            play_y = int(info["height"])
                    except Exception:
                        pass
                res = write_ass(
                    self._output_path,
                    self._cues,
                    self._style,
                    play_res_x=play_x,
                    play_res_y=play_y,
                    cancel_event=self._cancel,
                    allow_empty=False,
                )
                self.progressChanged.emit(1.0, "ASS 样式字幕导出完成")
                self.finishedOk.emit(str(res))
                return

            # Video / Audio-video exports require FFmpeg + media + live cues SRT
            if not self._media_path or not Path(self._media_path).is_file():
                raise RuntimeError("请先加载音视频文件再导出视频成片")
            if not self._cues:
                raise RuntimeError("当前没有可导出的字幕内容")

            TMP_DIR.mkdir(parents=True, exist_ok=True)
            temp_srt = TMP_DIR / f"export_{os.getpid()}_{int(time.time() * 1000)}.srt"
            write_srt(temp_srt, self._cues)

            def _on_prog(frac: float, msg: str) -> None:
                self.progressChanged.emit(max(0.0, min(1.0, float(frac))), str(msg))

            if fmt == "hard_mp4":
                if self._is_audio:
                    from ..core.downloader import export_audio_video
                    self.progressChanged.emit(0.03, "正在渲染音频歌词成片…")
                    res = export_audio_video(
                        Path(self._media_path),
                        temp_srt,
                        self._output_path,
                        ffmpeg_path=self._ffmpeg_path,
                        style=self._style,
                        title=self._title or Path(self._media_path).stem,
                        cancel_event=self._cancel,
                        on_log=self.logLine.emit,
                        on_progress=_on_prog,
                    )
                else:
                    from ..core.downloader import burn_subtitles
                    self.progressChanged.emit(0.03, "正在硬压样式字幕到视频…")
                    res = burn_subtitles(
                        Path(self._media_path),
                        temp_srt,
                        self._output_path,
                        ffmpeg_path=self._ffmpeg_path,
                        style=self._style,
                        soft_sub=False,
                        crf=self._crf,
                        cancel_event=self._cancel,
                        on_log=self.logLine.emit,
                        on_progress=_on_prog,
                    )
                self.progressChanged.emit(1.0, "视频成片导出完成")
                self.finishedOk.emit(str(res))
                return

            if fmt == "soft_mp4":
                from ..core.downloader import burn_subtitles
                self.progressChanged.emit(0.15, "正在极速封装软字幕 MP4…")
                res = burn_subtitles(
                    Path(self._media_path),
                    temp_srt,
                    self._output_path,
                    ffmpeg_path=self._ffmpeg_path,
                    soft_sub=True,
                    cancel_event=self._cancel,
                    on_log=self.logLine.emit,
                    on_progress=_on_prog,
                )
                self.progressChanged.emit(1.0, "软字幕封装完成")
                self.finishedOk.emit(str(res))
                return

            raise RuntimeError(f"不支持的导出格式：{fmt}")

        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if temp_srt is not None:
                try:
                    temp_srt.unlink(missing_ok=True)
                except Exception:
                    pass


class ExportMediaDialog(QDialog):
    """Flat, dark/light-aware commercial export dialog for video, audio-video, and subtitles."""

    def __init__(
        self,
        cfg_store: ConfigStore,
        media_path: str,
        cues: list[Cue],
        style: dict[str, Any],
        offset_ms: int = 0,
        is_audio: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cfg_store = cfg_store
        self._media_path = (media_path or "").strip()
        self._cues = _shifted_cues(cues, offset_ms)
        self._style = dict(style)
        self._is_audio = bool(is_audio)
        self._worker: _ExportWorker | None = None
        self._last_output = ""
        self._user_edited_path = False

        self.setWindowTitle("导出成片 / 字幕")
        self.setModal(True)
        self.resize(540, 480)
        self.setMinimumWidth(480)

        self._apply_dialog_theme()
        self._build_ui()
        self._sync_format_state()
        self._suggest_output_path()

    def _apply_dialog_theme(self) -> None:
        t = tokens()
        qss = build_window_qss() + f"""
            QDialog {{
                background-color: {t["canvas"]};
                color: {t["text"]};
            }}
            RadioButton {{
                color: {t["text"]};
                font-size: 13px;
                font-weight: 600;
                background: transparent;
            }}
            RadioButton:disabled {{
                color: {t["btn_disabled_text"]};
            }}
            QFrame#VSubExportOptionRow {{
                background-color: {t["surface"]};
                border: 1px solid {t["divider"]};
                border-radius: 8px;
            }}
        """
        self.setStyleSheet(qss)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header
        hdr = QVBoxLayout()
        hdr.setSpacing(3)
        hdr.addWidget(SubtitleLabel("导出成片 / 字幕"))
        has_media = bool(self._media_path and Path(self._media_path).is_file())
        media_name = Path(self._media_path).name if has_media else "未加载音视频（仅可导出字幕）"
        kind_tag = "纯音频" if self._is_audio else ("视频" if has_media else "仅字幕")
        self.meta_label = QLabel(f"{kind_tag} · {media_name} · {len(self._cues)} 句字幕")
        self.meta_label.setProperty("role", "muted")
        hdr.addWidget(self.meta_label)
        root.addLayout(hdr)
        root.addWidget(make_divider())

        # Format selection
        sec_fmt = QLabel("选择导出格式")
        sec_fmt.setProperty("role", "section")
        root.addWidget(sec_fmt)

        self._fmt_group = QButtonGroup(self)
        self._radios: dict[str, RadioButton] = {}

        hard_title = "音频歌词成片 (.mp4)" if self._is_audio else "硬压样式视频 (.mp4)"
        hard_desc = (
            "1280×720 深色舞台 + 当前样式大字字幕，自动转为通用 AAC MP4"
            if self._is_audio
            else "将当前画面所见字幕样式（字体/描边/背景/边距）精准烧录进画面"
        )
        soft_desc = (
            "纯音频源不支持软字幕封装"
            if self._is_audio
            else "无损极速封装字幕轨（几秒完成，播放器内可开关字幕）"
        )

        options = [
            ("hard_mp4", hard_title, hard_desc),
            ("soft_mp4", "软字幕封装视频 (.mp4)", soft_desc),
            ("ass", "样式字幕文件 (.ass)", "完整保留当前字体、颜色、描边、背景盒与边距参数"),
            ("srt", "标准字幕文件 (.srt)", "通用双语/单语时间轴字幕（含当前编辑与偏移）"),
            ("lrc", "歌词文件 (.lrc)", "标准 [mm:ss.xx] 同步歌词，适合音乐与播客播放器"),
            ("txt", "纯文本稿件 (.txt)", "导出干净的字幕文本，可选是否附带时间戳"),
        ]

        opt_box = QVBoxLayout()
        opt_box.setSpacing(6)
        for key, title, desc in options:
            row_frame = QFrame()
            row_frame.setObjectName("VSubExportOptionRow")
            rl = QHBoxLayout(row_frame)
            rl.setContentsMargins(12, 8, 12, 8)
            rl.setSpacing(8)
            rb = RadioButton(title)
            rb.setProperty("fmt_key", key)
            attach_hover_tip(rb, desc)
            self._fmt_group.addButton(rb)
            self._radios[key] = rb
            rl.addWidget(rb, 1)
            rl.addWidget(make_info_tip(desc, row_frame))
            opt_box.addWidget(row_frame)

        root.addLayout(opt_box)

        # Quality / Extra options row
        self._opts_row = QWidget()
        ol = QHBoxLayout(self._opts_row)
        ol.setContentsMargins(0, 2, 0, 2)
        ol.setSpacing(8)

        self.lbl_quality = BodyLabel("视频画质")
        self.tip_quality = make_info_tip("CRF 数值越小画质越高、体积越大；CRF 20 为推荐均衡档", self)
        self.cmb_quality = ComboBox()
        self.cmb_quality.addItem("高画质 (CRF 18)", userData=18)
        self.cmb_quality.addItem("均衡推荐 (CRF 20)", userData=20)
        self.cmb_quality.addItem("小体积 (CRF 24)", userData=24)
        self.cmb_quality.setCurrentIndex(1)
        self.cmb_quality.setMinimumWidth(170)

        self.chk_txt_ts = CheckBox("附带时间戳")
        self.chk_txt_ts.setChecked(False)
        attach_hover_tip(self.chk_txt_ts, "导出纯文本时在每行前附带 [MM:SS] 时间戳")

        ol.addWidget(self.lbl_quality)
        ol.addWidget(self.tip_quality)
        ol.addWidget(self.cmb_quality)
        ol.addWidget(self.chk_txt_ts)
        ol.addStretch(1)
        root.addWidget(self._opts_row)

        # Output file path picker
        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        path_lbl = BodyLabel("输出路径")
        path_lbl.setMinimumWidth(62)
        self.path_edit = LineEdit()
        self.path_edit.setPlaceholderText("选择导出文件保存位置…")
        self.path_edit.textEdited.connect(lambda _t: setattr(self, "_user_edited_path", True))
        self.btn_browse = PushButton(FluentIcon.FOLDER, "浏览")
        self.btn_browse.clicked.connect(self._browse_output)
        path_row.addWidget(path_lbl)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.btn_browse)
        root.addLayout(path_row)

        # Real-time progress bar + status
        prog_box = QVBoxLayout()
        prog_box.setSpacing(6)
        self.progress_bar = ProgressBar()
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label = CaptionLabel("准备就绪，点击下方开始导出")
        prog_box.addWidget(self.progress_bar)
        prog_box.addWidget(self.status_label)
        root.addLayout(prog_box)

        # Set default checked format & wire toggle signals AFTER all child widgets exist
        if not has_media:
            self._radios["hard_mp4"].setEnabled(False)
            self._radios["soft_mp4"].setEnabled(False)
            self._radios["ass"].setChecked(True)
        elif self._is_audio:
            self._radios["soft_mp4"].setEnabled(False)
            self._radios["hard_mp4"].setChecked(True)
        else:
            self._radios["hard_mp4"].setChecked(True)

        for rb in self._radios.values():
            rb.toggled.connect(self._on_format_toggled)

        root.addStretch(1)
        root.addWidget(make_divider())

        # Footer action buttons
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.btn_open_dir = PushButton(FluentIcon.FOLDER, "打开输出目录")
        self.btn_open_dir.setVisible(False)
        self.btn_open_dir.clicked.connect(self._open_output_dir)
        foot.addWidget(self.btn_open_dir)
        foot.addStretch(1)

        self.btn_cancel = PushButton("取消导出")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_export)
        foot.addWidget(self.btn_cancel)

        self.btn_close = PushButton("关闭")
        self.btn_close.clicked.connect(self.close)
        foot.addWidget(self.btn_close)

        self.btn_start = PrimaryPushButton(FluentIcon.SHARE, "开始导出")
        self.btn_start.clicked.connect(self._start_export)
        foot.addWidget(self.btn_start)
        root.addLayout(foot)

    def selected_format(self) -> str:
        for key, rb in self._radios.items():
            if rb.isChecked():
                return key
        return "ass"

    def _on_format_toggled(self, checked: bool) -> None:
        if not checked:
            return
        self._sync_format_state()
        if not self._user_edited_path:
            self._suggest_output_path()
        else:
            self._sync_path_extension()

    def _expected_extension(self, fmt: str | None = None) -> str:
        return FORMAT_EXTENSIONS.get(fmt or self.selected_format(), ".mp4")

    def _sync_path_extension(self) -> None:
        cur = self.path_edit.text().strip()
        if not cur:
            self._suggest_output_path()
            return
        expected = self._expected_extension()
        p = Path(cur)
        if p.suffix.lower() != expected:
            self.path_edit.setText(str(p.with_suffix(expected)))

    def _confirm_overwrite(self, target: Path) -> bool:
        ans = QMessageBox.question(
            self,
            "确认覆盖文件",
            f"目标文件已存在：\n{target}\n\n是否覆盖？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return ans == QMessageBox.StandardButton.Yes

    def _sync_format_state(self) -> None:
        fmt = self.selected_format()
        show_q = fmt == "hard_mp4" and not self._is_audio
        self.lbl_quality.setVisible(show_q)
        self.tip_quality.setVisible(show_q)
        self.cmb_quality.setVisible(show_q)
        self.chk_txt_ts.setVisible(fmt == "txt")
        self._opts_row.setVisible(show_q or fmt == "txt")

    def _suggest_output_path(self) -> None:
        out_dir = self.cfg_store.output_dir()
        stem = Path(self._media_path).stem if self._media_path else "subtitles"
        fmt = self.selected_format()
        suffix_map = {
            "hard_mp4": "-lyrics.mp4" if self._is_audio else "-subbed.mp4",
            "soft_mp4": "-softsub.mp4",
            "ass": ".ass",
            "srt": ".srt",
            "lrc": ".lrc",
            "txt": ".txt",
        }
        suggested = out_dir / f"{stem}{suffix_map.get(fmt, '.mp4')}"
        self.path_edit.setText(str(suggested))

    def _browse_output(self) -> None:
        fmt = self.selected_format()
        filters = {
            "hard_mp4": "MP4 视频 (*.mp4)",
            "soft_mp4": "MP4 视频 (*.mp4)",
            "ass": "ASS 样式字幕 (*.ass)",
            "srt": "SRT 字幕 (*.srt)",
            "lrc": "LRC 歌词 (*.lrc)",
            "txt": "纯文本 (*.txt)",
        }
        cur = self.path_edit.text().strip() or str(self.cfg_store.output_dir())
        path, _ = QFileDialog.getSaveFileName(self, "选择导出文件路径", cur, filters.get(fmt, "所有文件 (*.*)"))
        if path:
            p = Path(path)
            expected = self._expected_extension(fmt)
            if p.suffix.lower() != expected:
                p = p.with_suffix(expected)
            self._user_edited_path = True
            self.path_edit.setText(str(p))

    def _set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_browse.setEnabled(not running)
        self.path_edit.setEnabled(not running)
        self.cmb_quality.setEnabled(not running)
        self.chk_txt_ts.setEnabled(not running)
        for key, rb in self._radios.items():
            if running:
                rb.setEnabled(False)
            else:
                has_media = bool(self._media_path and Path(self._media_path).is_file())
                if key == "hard_mp4":
                    rb.setEnabled(has_media)
                elif key == "soft_mp4":
                    rb.setEnabled(has_media and not self._is_audio)
                else:
                    rb.setEnabled(True)

    def _start_export(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        out_path = self.path_edit.text().strip()
        if not out_path:
            self._suggest_output_path()
            out_path = self.path_edit.text().strip()

        if not self._cues:
            self.status_label.setText("当前没有字幕内容，请先加载字幕或完成转写")
            return

        fmt = self.selected_format()
        expected_ext = self._expected_extension(fmt)
        out_p = Path(out_path)
        if out_p.suffix.lower() != expected_ext:
            self.status_label.setText(f"输出文件扩展名必须为 {expected_ext}，请修正路径后再导出")
            return

        if self._media_path and paths_refer_to_same_file(out_p, self._media_path):
            self.status_label.setText("输出路径不能与源媒体文件相同，请更换保存位置")
            return

        ffmpeg = find_ffmpeg(self.cfg_store.data)
        if fmt in ("hard_mp4", "soft_mp4") and (not ffmpeg or not Path(ffmpeg).is_file()):
            self.status_label.setText("未找到 ffmpeg，请在「设置」页配置路径")
            return

        if out_p.exists() and not self._confirm_overwrite(out_p):
            self.status_label.setText("已取消覆盖已有文件")
            return

        self.btn_open_dir.setVisible(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("正在启动导出任务…")
        self._set_running(True)

        crf_raw = self.cmb_quality.currentData()
        crf = 20 if crf_raw is None else int(crf_raw)
        title = Path(self._media_path).stem if self._media_path else ""

        w = _ExportWorker(
            fmt=fmt,
            media_path=self._media_path,
            cues=self._cues,
            style=self._style,
            output_path=out_path,
            ffmpeg_path=ffmpeg,
            is_audio=self._is_audio,
            crf=crf,
            with_timestamps=self.chk_txt_ts.isChecked(),
            title=title,
            parent=self,
        )
        w.progressChanged.connect(self._on_progress)
        w.finishedOk.connect(self._on_finished)
        w.failed.connect(self._on_failed)
        w.cancelled.connect(self._on_cancelled)
        self._worker = w
        w.start()

    def _cancel_export(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.status_label.setText("正在取消导出…")
            self.btn_cancel.setEnabled(False)
            self._worker.cancel()

    def _on_progress(self, frac: float, label: str) -> None:
        self.progress_bar.setValue(int(round(max(0.0, min(1.0, frac)) * 100)))
        if label:
            self.status_label.setText(label)

    def _on_finished(self, out_path: str) -> None:
        self._set_running(False)
        self._last_output = out_path
        self.progress_bar.setValue(100)
        self.status_label.setText(f"导出成功：{Path(out_path).name}")
        self.btn_open_dir.setVisible(True)

    def _on_failed(self, msg: str) -> None:
        self._set_running(False)
        self.status_label.setText(f"导出失败：{msg}")

    def _on_cancelled(self) -> None:
        self._set_running(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("导出已取消")

    def _open_output_dir(self) -> None:
        target = Path(self._last_output) if self._last_output else self.cfg_store.output_dir()
        _open_folder_select(target)

    def _cleanup_worker(self) -> None:
        w = self._worker
        if w is None:
            return
        if w.isRunning():
            w.cancel()
            w.wait(3000)
        if w.isRunning():
            # Safely detach if subprocess shutdown is still unwinding so Qt never aborts on running QThread
            for sig in (w.progressChanged, w.finishedOk, w.failed, w.cancelled):
                try:
                    sig.disconnect()
                except Exception:
                    pass
            w.setParent(None)
            w.finished.connect(w.deleteLater)
        self._worker = None

    def done(self, result: int) -> None:
        self._cleanup_worker()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._cleanup_worker()
        super().closeEvent(event)
