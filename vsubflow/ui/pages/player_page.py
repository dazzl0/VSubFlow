"""Commercial Video/Audio Player with On-Video WYSIWYG Subtitle Canvas, Live Side Style Editor & Timeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ColorPickerButton,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    Slider,
    SwitchButton,
    TitleLabel,
    ToolButton,
    qconfig,
)

from ...core.config import ConfigStore
from ...core.srt import Cue, SubtitleIndex, format_short_time, write_srt
from ..export_dialog import ExportMediaDialog
from ..theme import attach_hover_tip, make_divider, make_info_tip, tokens
from ..video_stage import VideoSubtitleStage

_AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".opus", ".wma")

CUE_INDEX_ROLE = Qt.ItemDataRole.UserRole
CUE_RAW_TEXT_ROLE = Qt.ItemDataRole.UserRole + 1


def _format_cue_display(start_sec: float, raw_text: str) -> str:
    return f"[{format_short_time(start_sec)}]  {raw_text}"


class _CueItemDelegate(QStyledItemDelegate):
    """Inline multiline editor backed by CUE_RAW_TEXT_ROLE (decoupled from DisplayRole)."""

    def createEditor(self, parent, option, index):
        editor = QPlainTextEdit(parent)
        editor.setTabChangesFocus(True)
        editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        editor.installEventFilter(self)
        return editor

    def setEditorData(self, editor, index):
        raw = index.data(CUE_RAW_TEXT_ROLE)
        if raw is None:
            raw = ""
        editor.setPlainText(str(raw))
        editor.selectAll()

    def setModelData(self, editor, model, index):
        text = editor.toPlainText().strip()
        model.setData(index, text, CUE_RAW_TEXT_ROLE)

    def updateEditorGeometry(self, editor, option, index):
        rect = option.rect
        rect.setHeight(max(rect.height(), 56))
        editor.setGeometry(rect)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if isinstance(obj, QPlainTextEdit) and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            mods = event.modifiers()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (mods & Qt.KeyboardModifier.ShiftModifier):
                self.commitData.emit(obj)
                self.closeEditor.emit(obj, QStyledItemDelegate.EndEditHint.NoHint)
                return True
            if key == Qt.Key.Key_Escape:
                self.closeEditor.emit(obj, QStyledItemDelegate.EndEditHint.RevertModelCache)
                return True
        return super().eventFilter(obj, event)

_FALLBACK_VIDEO_SUB_STYLE: dict[str, Any] = {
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
    "bgAlpha": 55,
    "bgTransparent": True,
    "align": "center",
    "marginV": 48,
    "bilingualMode": "both",
    "radius": 10,
}

_FALLBACK_VIDEO_PRESETS: dict[str, dict[str, Any]] = {
    "经典黑金": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 34,
        "secondaryScale": 74,
        "color": "#FFFFFF",
        "secondaryColor": "#DCE1EB",
        "outlineColor": "#000000",
        "outlineWidth": 3,
        "shadow": 2,
        "bgColor": "#090A0D",
        "bgAlpha": 68,
        "bgTransparent": False,
        "align": "center",
        "marginV": 48,
        "radius": 10,
    },
    "电影无底": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 38,
        "secondaryScale": 70,
        "color": "#FFFFFF",
        "secondaryColor": "#E2E8F0",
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
        "secondaryScale": 76,
        "color": "#F7FAFF",
        "secondaryColor": "#9DC3F5",
        "outlineColor": "#0B1220",
        "outlineWidth": 2,
        "shadow": 1,
        "bgColor": "#141824",
        "bgAlpha": 74,
        "bgTransparent": False,
        "align": "center",
        "marginV": 44,
        "radius": 12,
    },
    "极简胶囊": {
        "fontFamily": "Microsoft YaHei UI",
        "fontWeight": "bold",
        "fontSize": 30,
        "secondaryScale": 72,
        "color": "#FFFFFF",
        "secondaryColor": "#A5ACB8",
        "outlineColor": "#000000",
        "outlineWidth": 2,
        "shadow": 0,
        "bgColor": "#111318",
        "bgAlpha": 80,
        "bgTransparent": False,
        "align": "center",
        "marginV": 42,
        "radius": 18,
    },
}


def _detect_audio_file(path: Path) -> bool:
    try:
        from ...core.audio_scraper import is_audio_file
        return bool(is_audio_file(path))
    except Exception:
        return path.suffix.lower() in _AUDIO_EXTS


def _get_default_video_style() -> dict[str, Any]:
    try:
        from ...core.config import DEFAULT_VIDEO_SUB_STYLE
        return dict(DEFAULT_VIDEO_SUB_STYLE)
    except Exception:
        return dict(_FALLBACK_VIDEO_SUB_STYLE)


def _get_video_presets() -> dict[str, dict[str, Any]]:
    try:
        from ...core.config import VIDEO_SUB_PRESETS
        return VIDEO_SUB_PRESETS
    except Exception:
        return _FALLBACK_VIDEO_PRESETS


class PlayerPage(QWidget):
    """Commercial flat video/audio player with on-frame subtitle stage, live side style studio & timeline."""

    overlayToggleRequested = Signal()
    openStyleRequested = Signal()
    timeSynced = Signal(float)
    subtitleLoaded = Signal(str)
    cuesEdited = Signal()
    offsetChanged = Signal(int)
    syncStyleToOverlayRequested = Signal(dict)
    openExportRequested = Signal()

    def __init__(self, cfg_store: ConfigStore, parent=None) -> None:
        super().__init__(parent)
        self.cfg_store = cfg_store
        self.setObjectName("PlayerPage")

        self.index = SubtitleIndex()
        self._video_path = ""
        self._srt_path = ""
        self._is_audio = False
        self._duration_ms = 0
        self._seeking = False
        self._active_cue_idx = -1
        off_raw = cfg_store.get("subtitle_offset_ms")
        self._offset_ms = 0 if off_raw is None else int(off_raw)
        self._loading_list = False
        self._syncing_style = False
        self._active_tab = 0

        # Media stack
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        vol_raw = cfg_store.get("player_volume")
        vol = 80 if vol_raw is None else int(vol_raw)
        self.audio.setVolume(max(0.0, min(1.0, vol / 100.0)))
        self.player.setAudioOutput(self.audio)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top Pinned Header ──
        hdr_w = QWidget()
        hdr_w.setObjectName("VSubPinnedHeader")
        hdr = QHBoxLayout(hdr_w)
        hdr.setContentsMargins(24, 14, 24, 12)
        hdr.setSpacing(8)
        tbox = QVBoxLayout()
        tbox.setSpacing(2)
        tbox.addWidget(TitleLabel("播放器"))
        self.title_hint = QLabel("尚未加载音视频")
        self.title_hint.setProperty("role", "muted")
        tbox.addWidget(self.title_hint)
        hdr.addLayout(tbox, 1)

        self.btn_open_vid = PushButton(FluentIcon.VIDEO, "打开音视频")
        self.btn_open_vid.clicked.connect(self._pick_video)
        hdr.addWidget(self.btn_open_vid)

        self.btn_open_srt = PushButton(FluentIcon.DOCUMENT, "加载字幕")
        self.btn_open_srt.clicked.connect(self._pick_srt)
        hdr.addWidget(self.btn_open_srt)

        self.btn_export = PrimaryPushButton(FluentIcon.SHARE, "导出成片 / 字幕")
        self.btn_export.clicked.connect(self.open_export_dialog)
        hdr.addWidget(self.btn_export)

        self.btn_overlay = PushButton(FluentIcon.LAYOUT, "桌面悬浮窗")
        self.btn_overlay.clicked.connect(self.overlayToggleRequested.emit)
        hdr.addWidget(self.btn_overlay)

        root.addWidget(hdr_w)
        root.addWidget(make_divider())

        # ── Main Horizontal Splitter: Left Video/Audio Stage + Right Studio/Timeline Pane ──
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(1)
        self.splitter.setChildrenCollapsible(False)

        # Left Pane: On-Video Subtitle Stage + Compact Transport Bar
        left_pane = QWidget()
        left_pane.setObjectName("VSubFlatPage")
        ll = QVBoxLayout(left_pane)
        ll.setContentsMargins(0, 0, 0, 12)
        ll.setSpacing(0)

        self.stage = VideoSubtitleStage(style=self._current_video_style(), parent=left_pane)
        self.player.setVideoOutput(self.stage.video_output())
        self.stage.doubleClicked.connect(self.toggle_play)
        self.stage.fileDropped.connect(self._on_file_dropped)
        self.stage.marginChanged.connect(self._on_stage_margin_changed)
        ll.addWidget(self.stage, 1)

        # Playback Controls directly beneath stage
        ctrl_wrap = QVBoxLayout()
        ctrl_wrap.setContentsMargins(18, 10, 18, 0)
        ctrl_wrap.setSpacing(8)

        seek_row = QHBoxLayout()
        seek_row.setSpacing(10)
        self.time_cur = CaptionLabel("00:00")
        self.time_cur.setMinimumWidth(46)
        self.seek_slider = Slider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
        self.seek_slider.sliderReleased.connect(self._on_seek_released)
        self.seek_slider.sliderMoved.connect(self._on_seek_moved)
        self.seek_slider.clicked.connect(self._seek_to_ms)
        self.seek_slider.valueChanged.connect(self._seek_to_ms)
        self.time_total = CaptionLabel("00:00")
        self.time_total.setMinimumWidth(46)
        self.time_total.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        seek_row.addWidget(self.time_cur)
        seek_row.addWidget(self.seek_slider, 1)
        seek_row.addWidget(self.time_total)
        ctrl_wrap.addLayout(seek_row)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.btn_play = ToolButton(FluentIcon.PLAY_SOLID)
        self.btn_play.setFixedSize(36, 36)
        self.btn_play.clicked.connect(self.toggle_play)
        ctrl_row.addWidget(self.btn_play)

        self.btn_stop = ToolButton(FluentIcon.CLOSE)
        self.btn_stop.setToolTip("停止")
        self.btn_stop.clicked.connect(self.stop_media)
        ctrl_row.addWidget(self.btn_stop)

        ctrl_row.addSpacing(8)
        ctrl_row.addWidget(CaptionLabel("音量"))
        self.vol_slider = Slider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(vol)
        self.vol_slider.setFixedWidth(84)
        self.vol_slider.valueChanged.connect(self._on_volume_changed)
        ctrl_row.addWidget(self.vol_slider)

        ctrl_row.addSpacing(6)
        self.speed_combo = ComboBox()
        for lbl, rate in (("0.75x", 0.75), ("1.0x", 1.0), ("1.25x", 1.25), ("1.5x", 1.5), ("2.0x", 2.0)):
            self.speed_combo.addItem(lbl, userData=rate)
        self.speed_combo.setCurrentIndex(1)
        self.speed_combo.setFixedWidth(82)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        ctrl_row.addWidget(self.speed_combo)

        ctrl_row.addStretch(1)

        ctrl_row.addWidget(
            make_info_tip(
                "拖动画面中的字幕可实时调节底边距；双击画面播停；支持直接拖入音视频或 SRT 文件",
                self,
            )
        )
        ctrl_wrap.addLayout(ctrl_row)

        ll.addLayout(ctrl_wrap)
        self.splitter.addWidget(left_pane)

        # ── Right Pane: Segmented Switch -> Tab 0 (画面样式) | Tab 1 (字幕时间轴) ──
        right_pane = QWidget()
        right_pane.setObjectName("VSubFlatPage")
        right_pane.setMinimumWidth(308)
        rl = QVBoxLayout(right_pane)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        # Segmented switcher header
        seg_wrap = QWidget()
        seg_lay = QHBoxLayout(seg_wrap)
        seg_lay.setContentsMargins(14, 12, 14, 10)
        seg_lay.setSpacing(6)

        self.btn_tab_style = PushButton("画面样式")
        self.btn_tab_style.setProperty("role", "seg")
        self.btn_tab_style.clicked.connect(lambda: self.set_side_tab(0))

        self.btn_tab_timeline = PushButton("字幕时间轴")
        self.btn_tab_timeline.setProperty("role", "seg")
        self.btn_tab_timeline.clicked.connect(lambda: self.set_side_tab(1))

        # Prevent qfluentwidgets StyleSheetManager from overwriting custom segmented QSS on theme switches
        try:
            from qfluentwidgets.common.style_sheet import styleSheetManager
            styleSheetManager.deregister(self.btn_tab_style)
            styleSheetManager.deregister(self.btn_tab_timeline)
        except Exception:
            pass
        qconfig.themeChanged.connect(self._on_global_theme_changed)
        self.destroyed.connect(self._disconnect_theme_signal)

        seg_lay.addWidget(self.btn_tab_style, 1)
        seg_lay.addWidget(self.btn_tab_timeline, 1)
        rl.addWidget(seg_wrap)
        rl.addWidget(make_divider())

        # Stacked right content
        self.side_stack = QStackedWidget()
        self.side_stack.addWidget(self._build_style_tab())
        self.side_stack.addWidget(self._build_timeline_tab())
        rl.addWidget(self.side_stack, 1)

        self.splitter.addWidget(right_pane)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([740, 340])
        root.addWidget(self.splitter, 1)

        # Sync initial tab and style controls
        self.set_side_tab(0)
        self.sync_style_controls(self._current_video_style())
        self.refresh_theme()

        # Wire media signals
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.playbackStateChanged.connect(self._on_state_changed)

        # Keyboard shortcuts (scoped to PlayerPage, ignored while editing text)
        self._bind_shortcut(Qt.Key.Key_Space, self.toggle_play)
        self._bind_shortcut(Qt.Key.Key_Left, lambda: self.seek_relative(-5000))
        self._bind_shortcut(Qt.Key.Key_Right, lambda: self.seek_relative(5000))
        self._bind_shortcut(Qt.Key.Key_Up, lambda: self.vol_slider.setValue(min(100, self.vol_slider.value() + 5)))
        self._bind_shortcut(Qt.Key.Key_Down, lambda: self.vol_slider.setValue(max(0, self.vol_slider.value() - 5)))

    # ────────────────── Style Store Helpers ──────────────────

    def _current_video_style(self) -> dict[str, Any]:
        if hasattr(self.cfg_store, "video_sub_style"):
            st = self.cfg_store.video_sub_style
            if isinstance(st, dict):
                base = _get_default_video_style()
                base.update(st)
                return base
        raw = self.cfg_store.get("video_sub_style")
        base = _get_default_video_style()
        if isinstance(raw, dict):
            base.update(raw)
        return base

    def _save_video_style_patch(self, patch: dict[str, Any], autosave: bool = True) -> dict[str, Any]:
        if hasattr(self.cfg_store, "update_video_sub_style"):
            return self.cfg_store.update_video_sub_style(patch, autosave=autosave)
        cur = self._current_video_style()
        cur.update(patch)
        self.cfg_store.set("video_sub_style", cur, autosave=autosave)
        return cur

    # ────────────────── Right Side Tab 0: Live Style Editor ──────────────────

    def _build_style_tab(self) -> QWidget:
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(0)

        scroll = ScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.enableTransparentBackground()

        body = QWidget()
        body.setObjectName("VSubFlatPage")
        scroll.setWidget(body)

        lay = QVBoxLayout(body)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(11)

        # 4 one-click presets in clean 2x2 grid
        sec_p_row = QHBoxLayout()
        sec_p_row.setSpacing(6)
        sec_p = QLabel("一键风格预设")
        sec_p.setProperty("role", "section")
        sec_p_row.addWidget(sec_p)
        sec_p_row.addWidget(make_info_tip("快速套用常用字幕排版风格，所见即所得并自动保存", self))
        sec_p_row.addStretch(1)
        lay.addLayout(sec_p_row)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(6)
        presets = _get_video_presets()
        for idx, name in enumerate(presets):
            btn = PushButton(name)
            btn.setProperty("role", "preset")
            btn.clicked.connect(lambda _c=False, n=name: self.apply_video_preset(n))
            preset_grid.addWidget(btn, idx // 2, idx % 2)
        lay.addLayout(preset_grid)

        lay.addWidget(make_divider())

        # Bilingual & Typography
        sec_t = QLabel("双语与排版")
        sec_t.setProperty("role", "section")
        lay.addWidget(sec_t)

        self.cmb_bilingual = ComboBox()
        for label, val in (("双语对照", "both"), ("仅译文", "zh"), ("仅原文", "orig")):
            self.cmb_bilingual.addItem(label, userData=val)
        self.cmb_bilingual.currentIndexChanged.connect(
            lambda: self._emit_style_patch({"bilingualMode": self.cmb_bilingual.currentData()})
        )
        lay.addLayout(self._ctrl_row("显示模式", self.cmb_bilingual))

        self.cmb_font = ComboBox()
        for fam in ("Microsoft YaHei UI", "思源黑体", "Noto Sans SC", "Segoe UI", "SimHei"):
            self.cmb_font.addItem(fam, userData=fam)
        self.cmb_font.currentIndexChanged.connect(
            lambda: self._emit_style_patch({"fontFamily": self.cmb_font.currentData()})
        )
        lay.addLayout(self._ctrl_row("字体", self.cmb_font))

        self.cmb_weight = ComboBox()
        self.cmb_weight.addItem("加粗", userData="bold")
        self.cmb_weight.addItem("常规", userData="normal")
        self.cmb_weight.currentIndexChanged.connect(
            lambda: self._emit_style_patch({"fontWeight": self.cmb_weight.currentData()})
        )
        lay.addLayout(self._ctrl_row("字重", self.cmb_weight))

        self.cmb_align = ComboBox()
        for label, val in (("居中", "center"), ("左对齐", "left"), ("右对齐", "right")):
            self.cmb_align.addItem(label, userData=val)
        self.cmb_align.currentIndexChanged.connect(
            lambda: self._emit_style_patch({"align": self.cmb_align.currentData()})
        )
        lay.addLayout(self._ctrl_row("对齐方式", self.cmb_align))

        self.sl_size, self.lb_size = self._slider_row(lay, "字号", 14, 96, "px", "fontSize")
        self.sl_sec_scale, self.lb_sec_scale = self._slider_row(lay, "副行比例", 50, 100, "%", "secondaryScale")
        self.sl_outline, self.lb_outline = self._slider_row(lay, "描边粗细", 0, 8, "px", "outlineWidth")
        self.sl_shadow, self.lb_shadow = self._slider_row(lay, "阴影偏移", 0, 8, "px", "shadow")
        self.sl_margin, self.lb_margin = self._slider_row(lay, "底部边距", 10, 220, "px", "marginV")

        lay.addWidget(make_divider())

        # Colors & Backdrop
        sec_c = QLabel("色彩与背景")
        sec_c.setProperty("role", "section")
        lay.addWidget(sec_c)

        self.cp_color = self._color_row(lay, "主文字色", "color")
        self.cp_sec_color = self._color_row(lay, "副文字色", "secondaryColor")
        self.cp_outline = self._color_row(lay, "描边颜色", "outlineColor")
        self.cp_bg = self._color_row(lay, "背景颜色", "bgColor")

        self.sl_bg_alpha, self.lb_bg_alpha = self._slider_row(lay, "背景透明", 0, 100, "%", "bgAlpha")
        self.sw_bg_trans = self._switch_row(lay, "背景全透明", "bgTransparent")

        lay.addStretch(1)
        wl.addWidget(scroll, 1)

        # Sticky bottom action bar inside Style Tab
        wl.addWidget(make_divider())
        foot = QWidget()
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(14, 10, 14, 12)
        fl.setSpacing(6)

        self.btn_sync_overlay = PushButton(FluentIcon.SYNC, "同步到桌面悬浮窗")
        attach_hover_tip(self.btn_sync_overlay, "将当前字体、颜色、描边、背景与双语模式同步到桌面悬浮窗")
        self.btn_sync_overlay.clicked.connect(self._on_sync_to_overlay)
        fl.addWidget(self.btn_sync_overlay, 1)

        btn_reset = PushButton("重置")
        btn_reset.setProperty("role", "link")
        btn_reset.clicked.connect(self._reset_video_style)
        fl.addWidget(btn_reset)
        wl.addWidget(foot)

        return wrapper

    # ────────────────── Right Side Tab 1: Subtitle Timeline ──────────────────

    def _build_timeline_tab(self) -> QWidget:
        pane = QWidget()
        rl = QVBoxLayout(pane)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(8)

        # Top stats + quick offset controls
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.cue_count_label = QLabel("0 句")
        self.cue_count_label.setProperty("role", "muted")
        top_row.addWidget(self.cue_count_label)
        top_row.addWidget(
            make_info_tip("单击字幕跳转播放进度；双击条目可直接编辑文本，修改后点击下方保存", self)
        )
        top_row.addStretch(1)

        btn_off_m = PushButton("-0.5s")
        btn_off_m.setMinimumWidth(62)
        btn_off_m.clicked.connect(lambda: self._adjust_offset(-500))
        self.offset_label = QLabel(self._format_offset())
        self.offset_label.setProperty("role", "value")
        self.offset_label.setMinimumWidth(46)
        self.offset_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        attach_hover_tip(self.offset_label, "字幕时间轴偏移：负值提前显示，正值延后显示")
        btn_off_p = PushButton("+0.5s")
        btn_off_p.setMinimumWidth(62)
        btn_off_p.clicked.connect(lambda: self._adjust_offset(500))
        top_row.addWidget(btn_off_m)
        top_row.addWidget(self.offset_label)
        top_row.addWidget(btn_off_p)
        rl.addLayout(top_row)

        # Instant keyword search filter
        self.search_edit = LineEdit()
        self.search_edit.setPlaceholderText("搜索字幕关键词…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._filter_cue_list)
        rl.addWidget(self.search_edit)

        self.cue_list = QListWidget()
        self.cue_list.setWordWrap(True)
        self.cue_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cue_list.setItemDelegate(_CueItemDelegate(self.cue_list))
        self.cue_list.itemClicked.connect(self._on_cue_clicked)
        self.cue_list.itemChanged.connect(self._on_cue_edited)
        rl.addWidget(self.cue_list, 1)

        self.btn_save_srt = PushButton(FluentIcon.SAVE, "保存字幕修改")
        self.btn_save_srt.setEnabled(False)
        self.btn_save_srt.clicked.connect(self._save_srt)
        rl.addWidget(self.btn_save_srt)

        return pane

    # ────────────────── Control Row Builders ──────────────────

    @staticmethod
    def _ctrl_row(label: str, widget: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        lb = BodyLabel(label)
        lb.setMinimumWidth(64)
        row.addWidget(lb)
        row.addWidget(widget, 1)
        return row

    def _slider_row(self, parent_layout: QVBoxLayout, label: str, lo: int, hi: int, unit: str, key: str):
        row = QHBoxLayout()
        row.setSpacing(8)
        lb = BodyLabel(label)
        lb.setMinimumWidth(64)
        sl = Slider(Qt.Orientation.Horizontal)
        sl.setRange(lo, hi)
        val_lb = QLabel(f"{lo}{unit}")
        val_lb.setProperty("role", "value")
        val_lb.setMinimumWidth(44)
        val_lb.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def _on_change(v: int) -> None:
            val_lb.setText(f"{v}{unit}")
            self._emit_style_patch({key: v})

        sl.valueChanged.connect(_on_change)
        row.addWidget(lb)
        row.addWidget(sl, 1)
        row.addWidget(val_lb)
        parent_layout.addLayout(row)
        return sl, val_lb

    def _color_row(self, parent_layout: QVBoxLayout, label: str, key: str) -> ColorPickerButton:
        row = QHBoxLayout()
        row.setSpacing(8)
        lb = BodyLabel(label)
        lb.setMinimumWidth(64)
        btn = ColorPickerButton(QColor("#FFFFFF"), label, self, enableAlpha=False)
        btn.setFixedWidth(78)
        hex_lb = QLabel("#FFFFFF")
        hex_lb.setProperty("role", "value")
        btn._hex_lb = hex_lb  # type: ignore[attr-defined]

        def _on_color(c: QColor) -> None:
            hx = c.name().upper()
            hex_lb.setText(hx)
            self._emit_style_patch({key: hx})

        btn.colorChanged.connect(_on_color)
        row.addWidget(lb)
        row.addWidget(btn)
        row.addWidget(hex_lb)
        row.addStretch(1)
        parent_layout.addLayout(row)
        return btn

    def _switch_row(self, parent_layout: QVBoxLayout, label: str, key: str) -> SwitchButton:
        row = QHBoxLayout()
        lb = BodyLabel(label)
        sw = SwitchButton()
        sw.setOnText("开")
        sw.setOffText("关")
        sw.checkedChanged.connect(lambda checked: self._emit_style_patch({key: bool(checked)}))
        row.addWidget(lb, 1)
        row.addWidget(sw)
        parent_layout.addLayout(row)
        return sw

    # ────────────────── Style Tab Actions ──────────────────

    def set_side_tab(self, idx: int) -> None:
        self._active_tab = 0 if idx == 0 else 1
        self.side_stack.setCurrentIndex(self._active_tab)
        self.btn_tab_style.setProperty("active", "true" if self._active_tab == 0 else "false")
        self.btn_tab_timeline.setProperty("active", "true" if self._active_tab == 1 else "false")
        self.refresh_theme()

    def _on_global_theme_changed(self, *_args) -> None:
        QTimer.singleShot(0, self.refresh_theme)

    def _disconnect_theme_signal(self, *_args) -> None:
        try:
            qconfig.themeChanged.disconnect(self._on_global_theme_changed)
        except Exception:
            pass

    def refresh_theme(self) -> None:
        try:
            from ..theme import style_seg_button
        except Exception:
            style_seg_button = None

        t = tokens()
        for btn, is_act in (
            (self.btn_tab_style, self._active_tab == 0),
            (self.btn_tab_timeline, self._active_tab == 1),
        ):
            if style_seg_button is not None:
                style_seg_button(btn, is_act)
            elif is_act:
                btn.setStyleSheet(
                    f"PushButton {{ background-color: {t['list_sel_bg']}; color: {t['accent']}; "
                    f"border: 1px solid {t['accent']}; border-radius: 6px; padding: 5px 10px; font-weight: 600; }}"
                )
            else:
                btn.setStyleSheet(
                    f"PushButton {{ background-color: transparent; color: {t['text_sec']}; "
                    f"border: 1px solid {t['border']}; border-radius: 6px; padding: 5px 10px; }}"
                    f"PushButton:hover {{ background-color: {t['surface_hover']}; color: {t['text']}; }}"
                )

    def _emit_style_patch(self, patch: dict[str, Any]) -> None:
        if self._syncing_style:
            return
        updated = self._save_video_style_patch(patch, autosave=True)
        self.stage.set_style(updated)

    def _on_stage_margin_changed(self, margin_v: int) -> None:
        updated = self._save_video_style_patch({"marginV": int(margin_v)}, autosave=True)
        self._syncing_style = True
        try:
            self.sl_margin.setValue(int(margin_v))
            self.lb_margin.setText(f"{int(margin_v)}px")
        finally:
            self._syncing_style = False
        self.stage.set_style(updated)

    def apply_video_preset(self, preset_name: str) -> None:
        preset = _get_video_presets().get(preset_name)
        if not preset:
            return
        updated = self._save_video_style_patch(preset, autosave=True)
        self.sync_style_controls(updated)
        self.stage.set_style(updated)

    def _reset_video_style(self) -> None:
        default_st = _get_default_video_style()
        updated = self._save_video_style_patch(default_st, autosave=True)
        self.sync_style_controls(updated)
        self.stage.set_style(updated)

    def _on_sync_to_overlay(self) -> None:
        st = self._current_video_style()
        self.syncStyleToOverlayRequested.emit(dict(st))

    def sync_style_controls(self, style: dict[str, Any]) -> None:
        self._syncing_style = True
        try:
            self._select_data(self.cmb_bilingual, style.get("bilingualMode", "both"))
            self._select_data(self.cmb_font, style.get("fontFamily", "Microsoft YaHei UI"))
            self._select_data(self.cmb_weight, style.get("fontWeight", "bold"))
            self._select_data(self.cmb_align, style.get("align", "center"))

            for sl, lb, key, unit, default in (
                (self.sl_size, self.lb_size, "fontSize", "px", 34),
                (self.sl_sec_scale, self.lb_sec_scale, "secondaryScale", "%", 74),
                (self.sl_outline, self.lb_outline, "outlineWidth", "px", 3),
                (self.sl_shadow, self.lb_shadow, "shadow", "px", 2),
                (self.sl_margin, self.lb_margin, "marginV", "px", 48),
                (self.sl_bg_alpha, self.lb_bg_alpha, "bgAlpha", "%", 55),
            ):
                val = int(round(float(style.get(key) if style.get(key) is not None else default)))
                sl.setValue(val)
                lb.setText(f"{val}{unit}")

            for btn, key, fallback in (
                (self.cp_color, "color", "#FFFFFF"),
                (self.cp_sec_color, "secondaryColor", "#DCE1EB"),
                (self.cp_outline, "outlineColor", "#000000"),
                (self.cp_bg, "bgColor", "#090A0D"),
            ):
                c = QColor(str(style.get(key) or fallback))
                if not c.isValid():
                    c = QColor(fallback)
                btn.setColor(c)
                btn._hex_lb.setText(c.name().upper())  # type: ignore[attr-defined]

            self.sw_bg_trans.setChecked(bool(style.get("bgTransparent", True)))
            self.stage.set_style(style)
        finally:
            self._syncing_style = False

    @staticmethod
    def _select_data(combo: ComboBox, val: Any) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == val:
                combo.setCurrentIndex(i)
                return

    # ────────────────── Export Dialog ──────────────────

    def open_export_dialog(self) -> None:
        self.openExportRequested.emit()
        if not self.index.cues and not self._video_path:
            InfoBar.warning(
                "尚未加载内容",
                "请先加载音视频或字幕后再导出",
                duration=2500,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        dlg = ExportMediaDialog(
            cfg_store=self.cfg_store,
            media_path=self._video_path,
            cues=list(self.index.cues),
            style=self._current_video_style(),
            offset_ms=self._offset_ms,
            is_audio=self._is_audio,
            parent=self.window(),
        )
        dlg.exec()

    # ────────────────── Keyboard, Drag-Drop & Playback API ──────────────────

    def _bind_shortcut(self, key: Qt.Key, callback) -> None:
        sc = QShortcut(QKeySequence(key), self)
        sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)

        def _guarded() -> None:
            fw = QApplication.focusWidget()
            if isinstance(fw, (QLineEdit, QPlainTextEdit)):
                return
            callback()

        sc.activated.connect(_guarded)

    def _on_file_dropped(self, path: str) -> None:
        p = Path(path)
        if not p.is_file():
            return
        ext = p.suffix.lower()
        if ext == ".srt":
            self.load_srt(str(p))
            InfoBar.success("已加载字幕", p.name, duration=2000, position=InfoBarPosition.TOP, parent=self)
        elif ext == ".ass":
            InfoBar.warning("暂不支持直接加载 ASS", "播放器目前支持加载 SRT 字幕文件", duration=2500, position=InfoBarPosition.TOP, parent=self)
        else:
            self.load_video(str(p), autoplay=False, clear_sub=False)
            InfoBar.success("已加载媒体", p.name, duration=2000, position=InfoBarPosition.TOP, parent=self)

    def seek_relative(self, delta_ms: int) -> None:
        target = max(0, self.player.position() + delta_ms)
        if self._duration_ms > 0:
            target = min(self._duration_ms, target)
        self.player.setPosition(target)

    def clear_subtitles(self) -> None:
        self._srt_path = ""
        self.index.set_cues([])
        self._rebuild_cue_list()
        self.btn_save_srt.setEnabled(False)
        self.cue_count_label.setText("0 句")
        self.stage.set_subtitle("", "")
        self.cuesEdited.emit()

    def set_offset_ms(self, offset_ms: int) -> None:
        self._offset_ms = int(offset_ms)
        self.offset_label.setText(self._format_offset())
        self.cfg_store.set("subtitle_offset_ms", self._offset_ms, autosave=True)
        self._sync_sub_at(self.player.position() / 1000.0)

    def _format_offset(self) -> str:
        return f"{self._offset_ms / 1000.0:+.1f}s"

    def _adjust_offset(self, delta_ms: int) -> None:
        self._offset_ms += delta_ms
        self.offset_label.setText(self._format_offset())
        self.cfg_store.set("subtitle_offset_ms", self._offset_ms, autosave=True)
        self.offsetChanged.emit(self._offset_ms)
        self._sync_sub_at(self.player.position() / 1000.0)

    def _pick_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择音视频文件",
            "",
            "音视频文件 (*.mp4 *.mkv *.webm *.mov *.avi *.mp3 *.m4a *.wav *.flac *.ogg *.aac *.opus *.wma);;所有文件 (*.*)",
        )
        if path:
            self.load_video(path, clear_sub=True)

    def _pick_srt(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择字幕文件", "", "SRT 字幕 (*.srt);;所有文件 (*.*)"
        )
        if path:
            self.load_srt(path)

    def load_video(self, path: str, autoplay: bool = False, clear_sub: bool = False) -> None:
        p = Path(path)
        if not p.is_file():
            return
        if clear_sub:
            self.clear_subtitles()
        self._video_path = str(p)
        self._is_audio = _detect_audio_file(p)
        self.player.setSource(QUrl.fromLocalFile(str(p)))
        tag = "[音频]" if self._is_audio else "[视频]"
        self.title_hint.setText(f"{tag} {p.name}")
        self.stage.set_has_media(True, title=p.stem)
        self.stage.set_audio_mode(self._is_audio, title=p.stem)
        self.cfg_store.set("last_video", str(p), autosave=True)
        self._sync_sub_at(self.player.position() / 1000.0)
        if autoplay:
            self.player.play()

    def load_srt(self, path: str) -> int:
        p = Path(path)
        if not p.is_file():
            return 0
        self._srt_path = str(p)
        count = self.index.load_file(p)
        self._rebuild_cue_list()
        self.btn_save_srt.setEnabled(count > 0)
        self.cue_count_label.setText(f"{count} 句")
        self.cfg_store.set("last_srt", str(p), autosave=True)
        self.subtitleLoaded.emit(str(p))
        self._sync_sub_at(self.player.position() / 1000.0)
        return count

    def _rebuild_cue_list(self) -> None:
        self._loading_list = True
        self.cue_list.clear()
        for idx, cue in enumerate(self.index.cues):
            item = QListWidgetItem(_format_cue_display(cue.start, cue.text))
            item.setData(CUE_INDEX_ROLE, idx)
            item.setData(CUE_RAW_TEXT_ROLE, cue.text)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            self.cue_list.addItem(item)
        self._loading_list = False
        self._active_cue_idx = -1
        if self.search_edit.text().strip():
            self._filter_cue_list(self.search_edit.text())
        else:
            self.cue_count_label.setText(f"{len(self.index.cues)} 句")

    def _filter_cue_list(self, keyword: str) -> None:
        kw = (keyword or "").strip().lower()
        visible_count = 0
        for row in range(self.cue_list.count()):
            item = self.cue_list.item(row)
            if item is None:
                continue
            if not kw:
                item.setHidden(False)
                visible_count += 1
                continue
            idx = item.data(Qt.ItemDataRole.UserRole)
            cue_text = self.index.cues[idx].text.lower() if (isinstance(idx, int) and 0 <= idx < len(self.index.cues)) else ""
            matched = (kw in cue_text) or (kw in item.text().lower())
            item.setHidden(not matched)
            if matched:
                visible_count += 1
        total = len(self.index.cues)
        if kw:
            self.cue_count_label.setText(f"{visible_count}/{total} 句")
        else:
            self.cue_count_label.setText(f"{total} 句")

    def _on_cue_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(idx, int) and 0 <= idx < len(self.index.cues):
            target_ms = int(self.index.cues[idx].start * 1000)
            self.player.setPosition(target_ms)
            self._sync_sub_at(self.index.cues[idx].start + 0.05)

    def _on_cue_edited(self, item: QListWidgetItem) -> None:
        if self._loading_list:
            return
        idx = item.data(CUE_INDEX_ROLE)
        if not (isinstance(idx, int) and 0 <= idx < len(self.index.cues)):
            return
        old = self.index.cues[idx]
        ts = format_short_time(old.start)
        prefix = f"[{ts}]"

        raw_role = item.data(CUE_RAW_TEXT_ROLE)
        if raw_role is not None and str(raw_role) != old.text:
            candidate = str(raw_role).replace("\r\n", "\n").strip()
        else:
            disp = item.text().replace("\r\n", "\n")
            if disp.startswith(prefix):
                disp = disp[len(prefix):]
            candidate = disp.strip()

        final_text = candidate if candidate else old.text
        formatted = _format_cue_display(old.start, final_text)
        if item.text() != formatted or item.data(CUE_RAW_TEXT_ROLE) != final_text:
            self._loading_list = True
            try:
                item.setData(CUE_RAW_TEXT_ROLE, final_text)
                item.setText(formatted)
            finally:
                self._loading_list = False
        if candidate and candidate != old.text:
            self.index.cues[idx] = Cue(start=old.start, end=old.end, text=final_text)
            self._sync_sub_at(self.player.position() / 1000.0)
            self.cuesEdited.emit()

    def _save_srt(self) -> None:
        if not self._srt_path:
            return
        write_srt(self._srt_path, self.index.cues)
        InfoBar.success("已保存", Path(self._srt_path).name, duration=2000, position=InfoBarPosition.TOP, parent=self)

    def toggle_play(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def stop_media(self) -> None:
        self.stage.stop_animations()
        self.player.stop()

    def current_time_sec(self) -> float:
        return self.player.position() / 1000.0

    def _on_position_changed(self, pos_ms: int) -> None:
        if not self._seeking:
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(pos_ms)
            self.seek_slider.blockSignals(False)
        self.time_cur.setText(format_short_time(pos_ms / 1000.0))
        self._sync_sub_at(pos_ms / 1000.0)

    def _sync_sub_at(self, sec: float) -> None:
        cur, nxt, idx = self.index.text_at(sec, offset_ms=self._offset_ms)

        # When stopped right at 0.0s before first cue begins, preview the first cue on stage
        # so the user can immediately adjust live WYSIWYG subtitle styles.
        display_cur = cur
        display_nxt = nxt
        if (
            not display_cur
            and self.index.cues
            and self.player.playbackState() == QMediaPlayer.PlaybackState.StoppedState
            and sec <= 0.05
        ):
            display_cur = self.index.cues[0].text
            display_nxt = self.index.cues[1].text if len(self.index.cues) > 1 else ""

        self.stage.set_subtitle(display_cur, display_nxt)

        if idx != self._active_cue_idx:
            self._active_cue_idx = idx
            if idx >= 0:
                for row in range(self.cue_list.count()):
                    it = self.cue_list.item(row)
                    if it is not None and it.data(Qt.ItemDataRole.UserRole) == idx:
                        if not it.isHidden():
                            self.cue_list.setCurrentRow(row)
                            self.cue_list.scrollToItem(it)
                        break

        self.timeSynced.emit(sec)

    def _on_duration_changed(self, dur_ms: int) -> None:
        self._duration_ms = dur_ms
        self.seek_slider.blockSignals(True)
        self.seek_slider.setRange(0, max(0, dur_ms))
        self.seek_slider.blockSignals(False)
        self.time_total.setText(format_short_time(dur_ms / 1000.0))

    def _seek_to_ms(self, pos_ms: int) -> None:
        target = max(0, int(pos_ms))
        if self._duration_ms > 0:
            target = min(self._duration_ms, target)
        self.time_cur.setText(format_short_time(target / 1000.0))
        self.player.setPosition(target)
        self._sync_sub_at(target / 1000.0)

    def _on_seek_moved(self, pos_ms: int) -> None:
        self._seek_to_ms(pos_ms)

    def _on_seek_released(self) -> None:
        self._seeking = False
        self._seek_to_ms(self.seek_slider.value())

    def _on_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.btn_play.setIcon(FluentIcon.PAUSE if playing else FluentIcon.PLAY_SOLID)
        self.stage.set_playing(playing)

    def _on_volume_changed(self, value: int) -> None:
        self.audio.setVolume(max(0.0, min(1.0, value / 100.0)))
        self.cfg_store.set("player_volume", value, autosave=False)

    def _on_speed_changed(self) -> None:
        rate = self.speed_combo.currentData()
        if rate:
            self.player.setPlaybackRate(float(rate))

    def set_overlay_open(self, opened: bool) -> None:
        self.btn_overlay.setText("关闭悬浮窗" if opened else "桌面悬浮窗")
