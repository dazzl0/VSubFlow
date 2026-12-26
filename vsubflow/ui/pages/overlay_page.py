"""Overlay style workshop: pinned QPixmap-cached preview + flat two-column controls."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ColorPickerButton,
    ComboBox,
    FluentIcon,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    Slider,
    SwitchButton,
    TitleLabel,
)

from ...core.config import DEFAULT_OVERLAY_STYLE, OVERLAY_PRESETS, ConfigStore
from ..overlay_painter import SubtitlePainter
from ..theme import make_divider, make_info_tip

_SAMPLE_CUR = "今天天气真好，我们去海边散步吧\n今日はいい天気ですね、海辺を散歩しましょう"
_SAMPLE_NEXT = "太棒了，我也正想出去透透气呢！"


class OverlayPreviewWidget(QWidget):
    """HiDPI QPixmap-cached preview canvas sharing SubtitlePainter with the real overlay."""

    def __init__(self, style: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._style = dict(style)
        self._locked_preview = False
        self._cache_pm: QPixmap | None = None
        self._cache_key: tuple | None = None
        self.setFixedHeight(156)

    def _make_key(self) -> tuple:
        dpr = round(self.devicePixelRatioF(), 2)
        style_items = tuple(sorted((k, repr(v)) for k, v in self._style.items()))
        return (dpr, self.width(), self.height(), self._locked_preview, style_items)

    def set_style(self, style: dict[str, Any]) -> None:
        self._style = dict(style)
        self._cache_key = None
        self.update()

    def set_locked_preview(self, locked: bool) -> None:
        if self._locked_preview == bool(locked):
            return
        self._locked_preview = bool(locked)
        self._cache_key = None
        self.update()

    def _render_cache(self) -> QPixmap:
        dpr = max(1.0, self.devicePixelRatioF())
        w = max(1, self.width())
        h = max(1, self.height())
        pm = QPixmap(int(round(w * dpr)), int(round(h * dpr)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)

        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Rounded clip directly on canvas — no surrounding card frame
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), 10, 10)
        p.setClipPath(clip)

        # Simulated dark video stage backdrop
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor("#182130"))
        grad.setColorAt(0.5, QColor("#253042"))
        grad.setColorAt(1.0, QColor("#0E131D"))
        p.fillRect(0, 0, w, h, grad)

        # Subtle diagonal grid lines to visualize transparency
        p.setPen(QColor(255, 255, 255, 13))
        for x in range(-h, w, 28):
            p.drawLine(x, 0, x + h, h)

        target_w = min(max(360, w - 32), int(self._style.get("width") or 1040))
        target_h = SubtitlePainter.measure_height(
            _SAMPLE_CUR, _SAMPLE_NEXT, self._style, target_w, locked=self._locked_preview
        )
        target_h = min(target_h, max(84, h - 18))
        rx = (w - target_w) / 2.0
        ry = (h - target_h) / 2.0

        SubtitlePainter.paint(
            p,
            QRectF(rx, ry, target_w, target_h),
            _SAMPLE_CUR,
            _SAMPLE_NEXT,
            self._style,
            locked=self._locked_preview,
            hover_lock=False,
        )
        p.end()
        return pm

    def paintEvent(self, _event) -> None:
        key = self._make_key()
        if self._cache_pm is None or self._cache_key != key:
            self._cache_pm = self._render_cache()
            self._cache_key = key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache_pm)
        p.end()


class OverlayPage(QWidget):
    """Flat style studio with pinned top preview and borderless 2-column controls."""

    styleChanged = Signal(dict)
    toggleOverlayRequested = Signal()
    toggleLockRequested = Signal()
    resetPosRequested = Signal()

    def __init__(self, cfg_store: ConfigStore, parent=None) -> None:
        super().__init__(parent)
        self.cfg_store = cfg_store
        self._syncing = False

        self.setObjectName("OverlayPage")
        self.setProperty("flat", True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ── Top Pinned Header + Presets + Preview (never scrolls away) ──
        pinned = QWidget()
        pinned.setObjectName("VSubPinnedHeader")
        pl = QVBoxLayout(pinned)
        pl.setContentsMargins(32, 22, 32, 16)
        pl.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        hdr.addWidget(TitleLabel("悬浮窗工坊"))
        hdr.addWidget(
            make_info_tip("所见即所得，所有参数实时同步到桌面悬浮字幕条；锁定后鼠标移入字幕区自动显示解锁按钮"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        hdr.addStretch(1)

        self.btn_toggle = PrimaryPushButton(FluentIcon.LAYOUT, "打开悬浮字幕条")
        self.btn_toggle.clicked.connect(self.toggleOverlayRequested.emit)
        hdr.addWidget(self.btn_toggle)

        self.btn_lock = PushButton(FluentIcon.PIN, "锁定穿透")
        self.btn_lock.clicked.connect(self.toggleLockRequested.emit)
        hdr.addWidget(self.btn_lock)

        self.btn_reset_pos = PushButton("重置位置")
        self.btn_reset_pos.clicked.connect(self.resetPosRequested.emit)
        hdr.addWidget(self.btn_reset_pos)
        pl.addLayout(hdr)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        p_lbl = QLabel("预设")
        p_lbl.setProperty("role", "muted")
        preset_row.addWidget(p_lbl)
        for name in OVERLAY_PRESETS:
            btn = PushButton(name)
            btn.setProperty("role", "preset")
            btn.clicked.connect(lambda _c=False, n=name: self.apply_preset(n))
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        btn_reset_style = PushButton("恢复默认样式")
        btn_reset_style.setProperty("role", "link")
        btn_reset_style.clicked.connect(self._reset_style)
        preset_row.addWidget(btn_reset_style)
        pl.addLayout(preset_row)

        self.preview = OverlayPreviewWidget(self.cfg_store.overlay)
        pl.addWidget(self.preview)
        outer.addWidget(pinned)

        outer.addWidget(make_divider())

        # ── Bottom Scrollable Flat 2-Column Controls (zero CardWidgets) ──
        scroll = ScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.enableTransparentBackground()

        body = QWidget()
        body.setObjectName("VSubFlatPage")
        scroll.setWidget(body)

        cols = QHBoxLayout(body)
        cols.setContentsMargins(32, 20, 32, 28)
        cols.setSpacing(28)

        # Left column: Typography & Outline
        tl = QVBoxLayout()
        tl.setSpacing(12)
        sec_a = QLabel("字体与描边")
        sec_a.setProperty("role", "section")
        tl.addWidget(sec_a)

        self.cmb_font = ComboBox()
        for fam in ("Microsoft YaHei UI", "思源黑体", "Noto Sans SC", "Segoe UI", "SimHei"):
            self.cmb_font.addItem(fam, userData=fam)
        self.cmb_font.currentIndexChanged.connect(
            lambda: self._emit_patch({"fontFamily": self.cmb_font.currentData()})
        )
        tl.addLayout(self._row("字体", self.cmb_font))

        self.cmb_weight = ComboBox()
        self.cmb_weight.addItem("加粗", userData="bold")
        self.cmb_weight.addItem("常规", userData="normal")
        self.cmb_weight.currentIndexChanged.connect(
            lambda: self._emit_patch({"fontWeight": self.cmb_weight.currentData()})
        )
        tl.addLayout(self._row("字重", self.cmb_weight))

        self.cmb_bilingual = ComboBox()
        for label, key in (("双语对照", "both"), ("仅译文", "zh"), ("仅原文", "orig")):
            self.cmb_bilingual.addItem(label, userData=key)
        self.cmb_bilingual.currentIndexChanged.connect(
            lambda: self._emit_patch({"bilingualMode": self.cmb_bilingual.currentData()})
        )
        tl.addLayout(self._row("语言显示", self.cmb_bilingual))

        self.sl_size, self.lb_size = self._slider_row(tl, "本句字号", 12, 96, "px", "fontSize")
        self.sl_next_scale, self.lb_next_scale = self._slider_row(tl, "下句比例", 40, 120, "%", "nextScale")
        self.sl_outline, self.lb_outline = self._slider_row(tl, "描边粗细", 0, 8, "px", "outlineWidth")
        self.sl_shadow, self.lb_shadow = self._slider_row(tl, "阴影偏移", 0, 10, "px", "shadow")

        tl.addSpacing(4)
        self.cp_fg = self._color_row(tl, "本句颜色", "color")
        self.cp_next_fg = self._color_row(tl, "下句颜色", "nextColor")
        self.cp_outline = self._color_row(tl, "描边颜色", "outlineColor")
        tl.addStretch(1)
        cols.addLayout(tl, 1)

        cols.addWidget(make_divider(vertical=True))

        # Right column: Layout & Backdrop
        ll = QVBoxLayout()
        ll.setSpacing(12)
        sec_b = QLabel("布局与背景")
        sec_b.setProperty("role", "section")
        ll.addWidget(sec_b)

        self.cmb_next_pos = ComboBox()
        for label, key in (("下方", "bottom"), ("上方", "top"), ("左侧", "left"), ("右侧", "right")):
            self.cmb_next_pos.addItem(label, userData=key)
        self.cmb_next_pos.currentIndexChanged.connect(
            lambda: self._emit_patch({"nextPos": self.cmb_next_pos.currentData()})
        )
        ll.addLayout(self._row("下句位置", self.cmb_next_pos))

        self.cmb_align = ComboBox()
        for label, key in (("居中", "center"), ("左对齐", "left"), ("右对齐", "right")):
            self.cmb_align.addItem(label, userData=key)
        self.cmb_align.currentIndexChanged.connect(
            lambda: self._emit_patch({"align": self.cmb_align.currentData()})
        )
        ll.addLayout(self._row("对齐方式", self.cmb_align))

        self.sl_gap, self.lb_gap = self._slider_row(ll, "行间距", 0, 32, "px", "lineGap")
        self.sl_width, self.lb_width = self._slider_row(ll, "字幕条宽度", 360, 2000, "px", "width")
        self.sl_radius, self.lb_radius = self._slider_row(ll, "圆角半径", 0, 32, "px", "radius")
        self.sl_alpha, self.lb_alpha = self._slider_row(ll, "背景不透明", 0, 100, "%", "bgAlpha")
        self.cp_bg = self._color_row(ll, "背景颜色", "bgColor")
        self.cp_accent = self._color_row(ll, "彩线颜色", "accentColor")

        ll.addSpacing(4)
        self.sw_show_cur = self._switch_row(ll, "显示本句字幕", "showCur")
        self.sw_show_next = self._switch_row(ll, "显示下一句预览", "showNext")
        self.sw_accent = self._switch_row(ll, "顶部强调彩线", "showAccent")
        self.sw_transparent = self._switch_row(ll, "背景全透明", "bgTransparent")
        self.sw_show_lock = self._switch_row(ll, "显示锁按钮", "showLock")
        self.sw_topmost = self._switch_row(ll, "始终置顶", "topmost")
        ll.addStretch(1)
        cols.addLayout(ll, 1)

        outer.addWidget(scroll, 1)

        self.sync_from_style(self.cfg_store.overlay)

    @staticmethod
    def _row(label: str, widget: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        lb = BodyLabel(label)
        lb.setMinimumWidth(84)
        row.addWidget(lb)
        row.addWidget(widget, 1)
        return row

    def _slider_row(self, parent_layout: QVBoxLayout, label: str, lo: int, hi: int, unit: str, key: str):
        row = QHBoxLayout()
        row.setSpacing(10)
        lb = BodyLabel(label)
        lb.setMinimumWidth(84)
        sl = Slider(Qt.Orientation.Horizontal)
        sl.setRange(lo, hi)
        val_lb = QLabel(f"{lo}{unit}")
        val_lb.setProperty("role", "value")
        val_lb.setMinimumWidth(52)
        val_lb.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def _on_change(v: int) -> None:
            val_lb.setText(f"{v}{unit}")
            self._emit_patch({key: v})

        sl.valueChanged.connect(_on_change)
        row.addWidget(lb)
        row.addWidget(sl, 1)
        row.addWidget(val_lb)
        parent_layout.addLayout(row)
        return sl, val_lb

    def _color_row(self, parent_layout: QVBoxLayout, label: str, key: str) -> ColorPickerButton:
        row = QHBoxLayout()
        row.setSpacing(10)
        lb = BodyLabel(label)
        lb.setMinimumWidth(84)
        btn = ColorPickerButton(QColor("#FFFFFF"), label, self, enableAlpha=False)
        btn.setFixedWidth(92)
        hex_lb = QLabel("#FFFFFF")
        hex_lb.setProperty("role", "value")
        btn._hex_lb = hex_lb  # type: ignore[attr-defined]

        def _on_color(c: QColor) -> None:
            hx = c.name().upper()
            hex_lb.setText(hx)
            self._emit_patch({key: hx})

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
        sw.checkedChanged.connect(lambda checked: self._emit_patch({key: bool(checked)}))
        row.addWidget(lb, 1)
        row.addWidget(sw)
        parent_layout.addLayout(row)
        return sw

    def _emit_patch(self, patch: dict[str, Any]) -> None:
        if self._syncing:
            return
        self.cfg_store.update_overlay(patch, autosave=True)
        self.preview.set_style(self.cfg_store.overlay)
        self.styleChanged.emit(dict(patch))

    def apply_preset(self, preset_name: str) -> None:
        preset = OVERLAY_PRESETS.get(preset_name)
        if not preset:
            return
        self.cfg_store.update_overlay(preset, autosave=True)
        self.sync_from_style(self.cfg_store.overlay)
        self.styleChanged.emit(dict(preset))

    def _reset_style(self) -> None:
        patch = {k: v for k, v in DEFAULT_OVERLAY_STYLE.items() if k not in ("x", "y", "locked")}
        patch.setdefault("bilingualMode", "both")
        self.cfg_store.update_overlay(patch, autosave=True)
        self.sync_from_style(self.cfg_store.overlay)
        self.styleChanged.emit(patch)

    def sync_from_style(self, style: dict[str, Any]) -> None:
        self._syncing = True
        try:
            self._select_data(self.cmb_font, style.get("fontFamily", "Microsoft YaHei UI"))
            self._select_data(self.cmb_weight, style.get("fontWeight", "bold"))
            self._select_data(self.cmb_bilingual, style.get("bilingualMode", "both"))
            self._select_data(self.cmb_next_pos, style.get("nextPos", "bottom"))
            self._select_data(self.cmb_align, style.get("align", "center"))

            for sl, lb, key, unit, default in (
                (self.sl_size, self.lb_size, "fontSize", "px", 30),
                (self.sl_next_scale, self.lb_next_scale, "nextScale", "%", 72),
                (self.sl_outline, self.lb_outline, "outlineWidth", "px", 3),
                (self.sl_shadow, self.lb_shadow, "shadow", "px", 1),
                (self.sl_gap, self.lb_gap, "lineGap", "px", 8),
                (self.sl_width, self.lb_width, "width", "px", 1040),
                (self.sl_radius, self.lb_radius, "radius", "px", 14),
                (self.sl_alpha, self.lb_alpha, "bgAlpha", "%", 72),
            ):
                val = int(round(float(style.get(key) if style.get(key) is not None else default)))
                sl.setValue(val)
                lb.setText(f"{val}{unit}")

            for btn, key, fallback in (
                (self.cp_fg, "color", "#FFFFFF"),
                (self.cp_next_fg, "nextColor", "#C8CDD6"),
                (self.cp_outline, "outlineColor", "#000000"),
                (self.cp_bg, "bgColor", "#090A0D"),
                (self.cp_accent, "accentColor", "#E85D2A"),
            ):
                c = QColor(str(style.get(key) or fallback))
                if not c.isValid():
                    c = QColor(fallback)
                btn.setColor(c)
                btn._hex_lb.setText(c.name().upper())  # type: ignore[attr-defined]

            self.sw_show_cur.setChecked(bool(style.get("showCur", True)))
            self.sw_show_next.setChecked(bool(style.get("showNext", True)))
            self.sw_accent.setChecked(bool(style.get("showAccent", True)))
            self.sw_transparent.setChecked(bool(style.get("bgTransparent", False)))
            self.sw_show_lock.setChecked(bool(style.get("showLock", True)))
            self.sw_topmost.setChecked(bool(style.get("topmost", True)))

            self.set_locked(bool(style.get("locked", False)))
            self.preview.set_style(style)
        finally:
            self._syncing = False

    @staticmethod
    def _select_data(combo: ComboBox, val: Any) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == val:
                combo.setCurrentIndex(i)
                return

    def set_overlay_open(self, opened: bool) -> None:
        self.btn_toggle.setText("关闭悬浮字幕条" if opened else "打开悬浮字幕条")

    def set_locked(self, locked: bool) -> None:
        self.btn_lock.setText("解除锁定" if locked else "锁定穿透")
        self.preview.set_locked_preview(locked)
