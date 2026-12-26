"""Settings page: flat preference sections separated by crisp 1px hairlines."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    SwitchButton,
    TitleLabel,
)

from ...core.config import DATA_DIR, ConfigStore
from ...core.tools import discover_all, find_demo_assets
from ..theme import StatusDot, apply_theme, make_divider, make_info_tip


class SettingsPage(ScrollArea):
    """Flat application preferences, tool detection, and quick demo loader."""

    loadDemoRequested = Signal(str, str)
    mediaModeChanged = Signal(str)

    def __init__(self, cfg_store: ConfigStore, parent=None) -> None:
        super().__init__(parent)
        self.cfg_store = cfg_store

        self.setObjectName("SettingsPage")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.enableTransparentBackground()

        container = QWidget()
        container.setObjectName("VSubFlatPage")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(20)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        hdr.addWidget(TitleLabel("设置"))
        hdr.addWidget(
            make_info_tip("管理外观主题、外部工具路径探测（已自动复用本机现有组件）、导出默认项与输出目录"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        hdr.addStretch(1)
        root.addLayout(hdr)

        # Appearance
        sec_app = QHBoxLayout()
        sec_app.setSpacing(8)
        sa = QLabel("界面主题")
        sa.setProperty("role", "section")
        sec_app.addWidget(sa)
        sec_app.addWidget(make_info_tip("切换深色、浅色或跟随系统外观"), 0, Qt.AlignmentFlag.AlignVCenter)
        sec_app.addStretch(1)

        self.cmb_theme = ComboBox()
        self.cmb_theme.addItem("深色（推荐）", userData="dark")
        self.cmb_theme.addItem("浅色", userData="light")
        self.cmb_theme.addItem("跟随系统", userData="auto")
        cur_theme = str(cfg_store.get("theme", "dark"))
        for i in range(self.cmb_theme.count()):
            if self.cmb_theme.itemData(i) == cur_theme:
                self.cmb_theme.setCurrentIndex(i)
                break
        self.cmb_theme.currentIndexChanged.connect(self._on_theme_changed)
        sec_app.addWidget(self.cmb_theme)
        root.addLayout(sec_app)

        root.addWidget(make_divider())

        # Tool Detection
        sec_tool = QVBoxLayout()
        sec_tool.setSpacing(12)
        thdr = QHBoxLayout()
        thdr.setSpacing(8)
        st = QLabel("本地工具路径")
        st.setProperty("role", "section")
        thdr.addWidget(st)
        thdr.addWidget(make_info_tip("路径留空时自动探测本机已安装的 FFmpeg / yt-dlp / llama-server"), 0, Qt.AlignmentFlag.AlignVCenter)
        thdr.addStretch(1)
        btn_recheck = PushButton(FluentIcon.SYNC, "重新检测")
        btn_recheck.setProperty("role", "link")
        btn_recheck.clicked.connect(self.refresh_tools)
        thdr.addWidget(btn_recheck)
        sec_tool.addLayout(thdr)

        self._tool_rows: dict[str, tuple[LineEdit, StatusDot]] = {}
        for key, cfg_key, title in (
            ("ffmpeg", "ffmpeg_path", "FFmpeg"),
            ("ytdlp", "ytdlp_path", "yt-dlp"),
            ("llama_server", "llama_server_path", "llama-server"),
        ):
            row = QHBoxLayout()
            row.setSpacing(10)
            lb = BodyLabel(title)
            lb.setMinimumWidth(96)
            ed = LineEdit()
            ed.setText(str(cfg_store.get(cfg_key, "")))
            ed.setPlaceholderText("自动探测")
            ed.editingFinished.connect(lambda k=cfg_key, e=ed: self._save_path(k, e.text()))
            dot = StatusDot("—", "neutral")
            dot.setMinimumWidth(70)
            btn = PushButton("浏览")
            btn.clicked.connect(lambda _c=False, k=cfg_key, e=ed: self._browse_exe(k, e))
            row.addWidget(lb)
            row.addWidget(ed, 1)
            row.addWidget(dot)
            row.addWidget(btn)
            sec_tool.addLayout(row)
            self._tool_rows[key] = (ed, dot)

        self.model_detect_lbl = QLabel("")
        self.model_detect_lbl.setProperty("role", "mono")
        self.model_detect_lbl.setWordWrap(True)
        sec_tool.addWidget(self.model_detect_lbl)

        # Download Cookies (yt-dlp)
        ck_row = QHBoxLayout()
        ck_row.setSpacing(8)
        ck_row.addWidget(BodyLabel("浏览器 Cookies (yt-dlp)"))
        ck_row.addWidget(
            make_info_tip("下载 B站高画质或 YouTube 登录视频时开启，可避免 412/403 风控"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        ck_row.addStretch(1)
        self.cmb_cookies = ComboBox()
        for label, key in (
            ("关闭（默认）", "none"),
            ("Microsoft Edge", "edge"),
            ("Google Chrome", "chrome"),
            ("Firefox", "firefox"),
            ("Brave", "brave"),
        ):
            self.cmb_cookies.addItem(label, userData=key)
        cur_ck = str(cfg_store.get("cookies_browser", "none"))
        for i in range(self.cmb_cookies.count()):
            if self.cmb_cookies.itemData(i) == cur_ck:
                self.cmb_cookies.setCurrentIndex(i)
                break
        self.cmb_cookies.currentIndexChanged.connect(
            lambda: self.cfg_store.set("cookies_browser", self.cmb_cookies.currentData() or "none", autosave=True)
        )
        ck_row.addWidget(self.cmb_cookies)
        sec_tool.addLayout(ck_row)

        # Export subtitle mode (hard burn vs soft mux)
        burn_row = QHBoxLayout()
        burn_row.setSpacing(8)
        burn_row.addWidget(BodyLabel("压制视频时使用软字幕封装"))
        burn_row.addWidget(
            make_info_tip("开启后秒级封装不重编码画质（播放器可开关字幕）；关闭则将样式字幕硬压进画面"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        burn_row.addStretch(1)
        self.sw_soft_sub = SwitchButton()
        self.sw_soft_sub.setOnText("开")
        self.sw_soft_sub.setOffText("关")
        self.sw_soft_sub.setChecked(bool(cfg_store.get("burn_soft_sub", False)))
        self.sw_soft_sub.checkedChanged.connect(self._on_soft_sub_changed)
        burn_row.addWidget(self.sw_soft_sub)
        sec_tool.addLayout(burn_row)
        root.addLayout(sec_tool)

        root.addWidget(make_divider())

        # Audio & Export Defaults
        sec_exp = QVBoxLayout()
        sec_exp.setSpacing(12)
        se_hdr = QHBoxLayout()
        se_hdr.setSpacing(8)
        se = QLabel("音频与导出默认项")
        se.setProperty("role", "section")
        se_hdr.addWidget(se)
        se_hdr.addWidget(
            make_info_tip("支持自动嗅探网页音频、直链/HLS 下载，导出 MP4 / ASS / SRT / LRC 歌词或 720p 歌词字幕视频"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        se_hdr.addStretch(1)
        self.exp_badge = QLabel("MP4 / ASS / SRT / LRC / TXT")
        self.exp_badge.setProperty("role", "badge")
        se_hdr.addWidget(self.exp_badge)
        sec_exp.addLayout(se_hdr)

        mm_row = QHBoxLayout()
        mm_row.setSpacing(8)
        mm_row.addWidget(BodyLabel("转写工作台默认模式"))
        mm_row.addWidget(
            make_info_tip("控制打开工作台时默认选中「视频转写」或「音频 / 网页音频爬取」"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        mm_row.addStretch(1)
        self.cmb_media_mode = ComboBox()
        self.cmb_media_mode.addItem("视频转写", userData="video")
        self.cmb_media_mode.addItem("音频 / 网页音频爬取", userData="audio")
        cur_mm = str(cfg_store.get("media_mode", "video"))
        for i in range(self.cmb_media_mode.count()):
            if self.cmb_media_mode.itemData(i) == cur_mm:
                self.cmb_media_mode.setCurrentIndex(i)
                break
        self.cmb_media_mode.currentIndexChanged.connect(self._on_media_mode_changed)
        mm_row.addWidget(self.cmb_media_mode)
        sec_exp.addLayout(mm_row)

        self.export_summary_lbl = QLabel("")
        self.export_summary_lbl.setProperty("role", "mono")
        self.export_summary_lbl.setWordWrap(True)
        sec_exp.addWidget(self.export_summary_lbl)
        root.addLayout(sec_exp)

        root.addWidget(make_divider())

        # Directories
        sec_dir = QVBoxLayout()
        sec_dir.setSpacing(12)
        sd = QLabel("存储目录")
        sd.setProperty("role", "section")
        sec_dir.addWidget(sd)

        self.ed_out = self._dir_row(sec_dir, "字幕输出目录", "output_dir", str(cfg_store.output_dir()))
        self.ed_cache = self._dir_row(sec_dir, "视频缓存目录", "cache_dir", str(cfg_store.cache_dir()))

        open_row = QHBoxLayout()
        btn_open_data = PushButton(FluentIcon.FOLDER, "打开配置与数据目录")
        btn_open_data.setProperty("role", "link")
        btn_open_data.clicked.connect(lambda: self._open_dir(str(DATA_DIR)))
        open_row.addWidget(btn_open_data)
        open_row.addStretch(1)
        sec_dir.addLayout(open_row)
        root.addLayout(sec_dir)

        root.addWidget(make_divider())

        # Quick Demo Loader
        sec_demo = QHBoxLayout()
        sec_demo.setSpacing(8)
        sdem = QLabel("快速体验")
        sdem.setProperty("role", "section")
        sec_demo.addWidget(sdem)
        sec_demo.addWidget(
            make_info_tip("一键载入本机已有的测试视频与字幕，直接预览内置播放器与桌面悬浮字幕效果"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        sec_demo.addStretch(1)
        btn_demo = PrimaryPushButton(FluentIcon.PLAY, "载入演示视频与字幕")
        btn_demo.clicked.connect(self._load_demo)
        sec_demo.addWidget(btn_demo)
        root.addLayout(sec_demo)

        root.addStretch(1)
        self.refresh_tools()

    def _dir_row(self, parent_layout: QVBoxLayout, label: str, cfg_key: str, val: str) -> LineEdit:
        row = QHBoxLayout()
        row.setSpacing(10)
        lb = BodyLabel(label)
        lb.setMinimumWidth(96)
        ed = LineEdit()
        ed.setText(val)
        ed.setReadOnly(True)
        btn = PushButton("更改")
        btn.clicked.connect(lambda: self._browse_dir(cfg_key, ed))
        btn_open = PushButton("打开")
        btn_open.clicked.connect(lambda: self._open_dir(ed.text()))
        row.addWidget(lb)
        row.addWidget(ed, 1)
        row.addWidget(btn)
        row.addWidget(btn_open)
        parent_layout.addLayout(row)
        return ed

    def _on_theme_changed(self) -> None:
        mode = self.cmb_theme.currentData() or "dark"
        self.cfg_store.set("theme", mode, autosave=True)
        apply_theme(mode)

    def _on_soft_sub_changed(self, checked: bool) -> None:
        self.cfg_store.set("burn_soft_sub", bool(checked), autosave=True)
        self.refresh_export_defaults()

    def _on_media_mode_changed(self) -> None:
        mode = self.cmb_media_mode.currentData() or "video"
        self.cfg_store.set("media_mode", mode, autosave=True)
        self.mediaModeChanged.emit(str(mode))

    def _save_path(self, cfg_key: str, val: str) -> None:
        self.cfg_store.set(cfg_key, val.strip(), autosave=True)
        self.refresh_tools()

    def _browse_exe(self, cfg_key: str, ed: LineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择可执行文件", "", "可执行文件 (*.exe);;所有文件 (*.*)")
        if path:
            ed.setText(path)
            self._save_path(cfg_key, path)

    def _browse_dir(self, cfg_key: str, ed: LineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择目录", ed.text())
        if d:
            ed.setText(d)
            self.cfg_store.set(cfg_key, d, autosave=True)

    @staticmethod
    def _open_dir(path: str) -> None:
        if os.name == "nt" and Path(path).exists():
            os.startfile(path)  # type: ignore[attr-defined]

    def refresh_tools(self) -> None:
        found = discover_all(self.cfg_store.data)
        for key, (ed, dot) in self._tool_rows.items():
            actual = found.get(key, "")
            if actual:
                dot.set_status("已就绪", "ok")
                ed.setPlaceholderText(actual)
            else:
                dot.set_status("未找到", "err")
                ed.setPlaceholderText("未检测到，请手动指定")
        mod = found.get("galtransl_model", "")
        self.model_detect_lbl.setText(f"自动发现本地翻译模型：{mod or '未找到（可在「模型」页手动选择）'}")
        self.refresh_export_defaults()

    def refresh_export_defaults(self) -> None:
        cur_mm = str(self.cfg_store.get("media_mode", "video") or "video")
        self.cmb_media_mode.blockSignals(True)
        try:
            for i in range(self.cmb_media_mode.count()):
                if self.cmb_media_mode.itemData(i) == cur_mm:
                    self.cmb_media_mode.setCurrentIndex(i)
                    break
        finally:
            self.cmb_media_mode.blockSignals(False)

        vstyle = self.cfg_store.get("video_sub_style") or {}
        font = vstyle.get("fontFamily", "Microsoft YaHei UI")
        size = vstyle.get("fontSize", 34)
        bmode = {"both": "双语对照", "zh": "仅译文", "orig": "仅原文"}.get(
            str(vstyle.get("bilingualMode", "both")), "双语对照"
        )
        burn_mode = "软字幕封装" if bool(self.cfg_store.get("burn_soft_sub", False)) else "硬压样式 ASS"
        self.export_summary_lbl.setText(
            f"成片导出：{burn_mode}   ·   画面字幕：{font} {size}px / {bmode}"
        )

    def _load_demo(self) -> None:
        vid, srt = find_demo_assets()
        if not vid or not srt:
            InfoBar.warning("未找到演示素材", "本地未检测到 clip60.mp4 / clip60.srt", duration=3000, position=InfoBarPosition.TOP, parent=self)
            return
        self.loadDemoRequested.emit(vid, srt)
