"""Theme tokens, high-contrast global QSS, flat hairline dividers, and status dots."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QWidget
from qfluentwidgets import Theme, ToolTipFilter, ToolTipPosition, isDarkTheme, setTheme, setThemeColor

ACCENT_HEX = "#E85D2A"
ASSETS_DIR = Path(__file__).resolve().parent.parent.parent / "assets"
ICON_SVG_PATH = ASSETS_DIR / "icon.svg"


def tokens(dark: bool | None = None) -> dict[str, str]:
    """Return high-contrast semantic color tokens for Dark or Light mode."""
    is_dark = isDarkTheme() if dark is None else bool(dark)
    if is_dark:
        return {
            "canvas": "#141519",
            "sidebar": "#101114",
            "surface": "#1B1D24",
            "surface_elev": "#20232C",
            "surface_hover": "#232630",
            "divider": "#252833",
            "border": "#303543",
            "text": "#F4F5F7",
            "text_sec": "#B2BAC8",
            "text_muted": "#8D96A6",
            "placeholder": "#8B94A5",
            "btn_bg": "#1E212A",
            "btn_hover": "#282C38",
            "btn_pressed": "#191B22",
            "btn_disabled_bg": "#181A20",
            "btn_disabled_text": "#78808F",
            "btn_disabled_border": "#252833",
            "seg_bg": "#16181F",
            "seg_active_bg": "#2A2E3B",
            "seg_active_border": "#E85D2A",
            "scroll_handle": "rgba(180, 190, 210, 0.24)",
            "scroll_handle_hover": "rgba(180, 190, 210, 0.44)",
            "accent": "#E85D2A",
            "accent_hover": "#F26E3D",
            "accent_pressed": "#CF4E1E",
            "ok": "#4ADE80",
            "warn": "#FBBF24",
            "err": "#F87171",
            "info": "#60A5FA",
            "neutral": "#8D96A6",
            "result_bg": "rgba(232, 93, 42, 0.09)",
            "hint_bg": "rgba(251, 191, 36, 0.08)",
            "list_sel_bg": "rgba(232, 93, 42, 0.16)",
            "badge_bg": "rgba(255, 255, 255, 0.07)",
        }
    return {
        "canvas": "#F7F7F5",
        "sidebar": "#EFEFEA",
        "surface": "#FFFFFF",
        "surface_elev": "#FFFFFF",
        "surface_hover": "#F0EFEA",
        "divider": "#E3E2DC",
        "border": "#D2D0C8",
        "text": "#18191C",
        "text_sec": "#4B5260",
        "text_muted": "#68707E",
        "placeholder": "#78808F",
        "btn_bg": "#FFFFFF",
        "btn_hover": "#F2F1EC",
        "btn_pressed": "#E8E6DF",
        "btn_disabled_bg": "#F2F2EE",
        "btn_disabled_text": "#9CA3AF",
        "btn_disabled_border": "#E3E2DC",
        "seg_bg": "#EAE9E3",
        "seg_active_bg": "#FFFFFF",
        "seg_active_border": "#D9501E",
        "scroll_handle": "rgba(24, 25, 28, 0.18)",
        "scroll_handle_hover": "rgba(24, 25, 28, 0.34)",
        "accent": "#D9501E",
        "accent_hover": "#E85D2A",
        "accent_pressed": "#BD4216",
        "ok": "#16A34A",
        "warn": "#D97706",
        "err": "#DC2626",
        "info": "#2563EB",
        "neutral": "#68707E",
        "result_bg": "rgba(217, 80, 30, 0.07)",
        "hint_bg": "rgba(217, 119, 6, 0.08)",
        "list_sel_bg": "rgba(217, 80, 30, 0.12)",
        "badge_bg": "rgba(24, 25, 28, 0.06)",
    }


def apply_theme(mode: str = "dark") -> None:
    """Apply Fluent theme mode ('dark' | 'light' | 'auto') and warm accent immediately."""
    m = (mode or "dark").strip().lower()
    if m == "light":
        setTheme(Theme.LIGHT)
    elif m == "auto":
        setTheme(Theme.AUTO)
    else:
        setTheme(Theme.DARK)
    setThemeColor(QColor(ACCENT_HEX))


def build_window_qss(dark: bool | None = None) -> str:
    """High-contrast, flat, commercial-grade stylesheet for MainWindow and QDialogs."""
    is_dark = isDarkTheme() if dark is None else bool(dark)
    t = tokens(is_dark)
    primary_fg = "#141519" if is_dark else "#FFFFFF"
    return f"""
        FluentWindow, QMainWindow {{
            background-color: {t["canvas"]};
            color: {t["text"]};
        }}
        QDialog {{
            background-color: {t["canvas"]};
            color: {t["text"]};
        }}
        NavigationInterface, NavigationPanel {{
            background-color: {t["sidebar"]};
            border-right: 1px solid {t["divider"]};
        }}
        FluentTitleBar {{
            background-color: {t["sidebar"]};
            color: {t["text"]};
            border-bottom: 1px solid {t["divider"]};
        }}
        FluentTitleBar > QLabel {{
            color: {t["text"]};
            font-weight: 700;
        }}
        StackedWidget, StackedWidget > QWidget {{
            background-color: {t["canvas"]};
            border: none;
        }}
        QScrollArea, QScrollArea > QWidget > QWidget {{
            background-color: transparent;
            border: none;
        }}
        QWidget#VSubFlatPage {{
            background-color: {t["canvas"]};
        }}
        QWidget#VSubPinnedHeader {{
            background-color: {t["canvas"]};
        }}
        QFrame#VSubDivider {{
            background-color: {t["divider"]};
            border: none;
        }}
        QFrame#VSubResultBar {{
            background-color: {t["result_bg"]};
            border: none;
            border-left: 3px solid {t["accent"]};
            border-radius: 6px;
        }}
        QFrame#VSubHintBar {{
            background-color: {t["hint_bg"]};
            border: none;
            border-left: 3px solid {t["warn"]};
            border-radius: 6px;
        }}
        QFrame#VSubSegGroup {{
            background-color: {t["seg_bg"]};
            border: 1px solid {t["divider"]};
            border-radius: 8px;
        }}
        QFrame#VSubRecentRow {{
            background-color: transparent;
            border: none;
            border-bottom: 1px solid {t["divider"]};
        }}
        QFrame#VSubRecentRow:hover {{
            background-color: {t["surface_hover"]};
        }}
        QLabel {{
            color: {t["text"]};
            background: transparent;
        }}
        QLabel[role="muted"] {{
            color: {t["text_sec"]};
        }}
        QLabel[role="subtle"] {{
            color: {t["text_muted"]};
        }}
        QLabel[role="mono"] {{
            color: {t["text_sec"]};
            font-family: Consolas, "Microsoft YaHei UI";
            font-size: 12px;
        }}
        QLabel[role="section"] {{
            color: {t["text"]};
            font-size: 14px;
            font-weight: 700;
        }}
        QLabel[role="value"] {{
            color: {t["text_sec"]};
            font-family: Consolas, "Microsoft YaHei UI";
            font-size: 12px;
        }}
        QLabel[role="badge"] {{
            color: {t["text_sec"]};
            background-color: {t["badge_bg"]};
            border: 1px solid {t["divider"]};
            border-radius: 4px;
            padding: 1px 6px;
            font-size: 11px;
            font-weight: 600;
        }}
        QLabel#VSubInfoTip {{
            color: {t["text_muted"]};
            background-color: {t["badge_bg"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            font-size: 11px;
            font-weight: 700;
            padding: 0px;
        }}
        QLabel#VSubInfoTip:hover {{
            color: {t["text"]};
            border-color: {t["accent"]};
            background-color: {t["list_sel_bg"]};
        }}
        TitleLabel {{
            color: {t["text"]};
            font-size: 24px;
            font-weight: 700;
        }}
        SubtitleLabel {{
            color: {t["text"]};
            font-size: 16px;
            font-weight: 600;
        }}
        StrongBodyLabel {{
            color: {t["text"]};
            font-size: 13px;
            font-weight: 600;
        }}
        BodyLabel {{
            color: {t["text"]};
            font-size: 13px;
        }}
        CaptionLabel {{
            color: {t["text_sec"]};
            font-size: 12px;
        }}
        PrimaryPushButton {{
            background-color: {t["accent"]};
            color: {primary_fg};
            border: 1px solid {t["accent"]};
            border-radius: 6px;
            padding: 6px 14px;
            font-weight: 600;
        }}
        PrimaryPushButton:hover {{
            background-color: {t["accent_hover"]};
            border-color: {t["accent_hover"]};
            color: {primary_fg};
        }}
        PrimaryPushButton:pressed {{
            background-color: {t["accent_pressed"]};
            border-color: {t["accent_pressed"]};
            color: {primary_fg};
        }}
        PrimaryPushButton:disabled {{
            background-color: {t["btn_disabled_bg"]};
            color: {t["btn_disabled_text"]};
            border: 1px solid {t["btn_disabled_border"]};
        }}
        PushButton, ToolButton {{
            background-color: {t["btn_bg"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 6px;
            padding: 5px 12px;
        }}
        PushButton:hover, ToolButton:hover {{
            background-color: {t["btn_hover"]};
            border-color: {t["text_muted"]};
            color: {t["text"]};
        }}
        PushButton:pressed, ToolButton:pressed {{
            background-color: {t["btn_pressed"]};
            color: {t["text"]};
        }}
        PushButton:disabled, ToolButton:disabled {{
            background-color: {t["btn_disabled_bg"]};
            color: {t["btn_disabled_text"]};
            border-color: {t["btn_disabled_border"]};
        }}
        PushButton[role="link"] {{
            background-color: transparent;
            border: none;
            color: {t["text_sec"]};
            padding: 4px 8px;
            border-radius: 5px;
        }}
        PushButton[role="link"]:hover {{
            background-color: {t["surface_hover"]};
            color: {t["text"]};
        }}
        PushButton[role="preset"] {{
            background-color: transparent;
            border: 1px solid {t["border"]};
            color: {t["text_sec"]};
            border-radius: 14px;
            padding: 3px 12px;
            font-size: 12px;
        }}
        PushButton[role="preset"]:hover {{
            background-color: {t["surface_hover"]};
            border-color: {t["accent"]};
            color: {t["text"]};
        }}
        PushButton[role="seg"] {{
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            color: {t["text_sec"]};
            padding: 5px 14px;
            font-size: 12px;
            font-weight: 500;
        }}
        PushButton[role="seg"]:hover {{
            background-color: {t["surface_hover"]};
            color: {t["text"]};
        }}
        PushButton[role="seg"][active="true"] {{
            background-color: {t["seg_active_bg"]};
            border: 1px solid {t["seg_active_border"]};
            color: {t["text"]};
            font-weight: 600;
        }}
        PushButton[role="seg"][active="true"]:hover {{
            background-color: {t["seg_active_bg"]};
            border: 1px solid {t["accent_hover"]};
            color: {t["text"]};
        }}
        LineEdit, PasswordLineEdit, EditableComboBox {{
            background-color: {t["surface"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 6px;
            padding: 4px 10px;
            selection-background-color: {t["accent"]};
            selection-color: #FFFFFF;
            placeholder-text-color: {t["placeholder"]};
        }}
        LineEdit:hover, PasswordLineEdit:hover, EditableComboBox:hover {{
            border-color: {t["text_muted"]};
        }}
        LineEdit:focus, PasswordLineEdit:focus, EditableComboBox:focus {{
            border: 1px solid {t["accent"]};
            background-color: {t["surface"]};
        }}
        PlainTextEdit {{
            background-color: {t["surface"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 6px;
            padding: 6px 8px;
            font-family: Consolas, "Microsoft YaHei UI";
            font-size: 12px;
            selection-background-color: {t["accent"]};
            selection-color: #FFFFFF;
            placeholder-text-color: {t["placeholder"]};
        }}
        ComboBox {{
            background-color: {t["surface"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 6px;
            padding: 5px 10px;
        }}
        ComboBox:hover {{
            border-color: {t["text_muted"]};
            background-color: {t["surface_hover"]};
        }}
        CheckBox {{
            color: {t["text"]};
            spacing: 8px;
        }}
        SwitchButton {{
            color: {t["text"]};
        }}
        QListWidget {{
            background-color: transparent;
            color: {t["text"]};
            border: none;
            outline: none;
            padding: 2px 0;
        }}
        QListWidget::item {{
            color: {t["text"]};
            padding: 8px 10px;
            border-left: 3px solid transparent;
            border-bottom: 1px solid {t["divider"]};
        }}
        QListWidget::item:hover {{
            background-color: {t["surface_hover"]};
        }}
        QListWidget::item:selected {{
            background-color: {t["list_sel_bg"]};
            border-left: 3px solid {t["accent"]};
            color: {t["text"]};
        }}
        QMenu {{
            background-color: {t["surface_elev"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            padding: 5px 4px;
        }}
        QMenu::item {{
            color: {t["text"]};
            padding: 6px 24px 6px 14px;
            border-radius: 5px;
            margin: 1px 4px;
        }}
        QMenu::item:selected {{
            background-color: {t["list_sel_bg"]};
            color: {t["text"]};
        }}
        QMenu::item:disabled {{
            color: {t["text_muted"]};
        }}
        QMenu::separator {{
            height: 1px;
            background-color: {t["divider"]};
            margin: 4px 10px;
        }}
        QToolTip {{
            background-color: {t["surface_elev"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 5px;
            padding: 4px 8px;
            font-size: 12px;
        }}
        QScrollBar:vertical {{
            background: transparent;
            width: 8px;
            margin: 2px 1px 2px 1px;
        }}
        QScrollBar::handle:vertical {{
            background: {t["scroll_handle"]};
            min-height: 28px;
            border-radius: 4px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {t["scroll_handle_hover"]};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
            background: transparent;
            height: 0px;
            border: none;
        }}
        QScrollBar:horizontal {{
            background: transparent;
            height: 8px;
            margin: 1px 2px 1px 2px;
        }}
        QScrollBar::handle:horizontal {{
            background: {t["scroll_handle"]};
            min-width: 28px;
            border-radius: 4px;
        }}
        QScrollBar::handle:horizontal:hover {{
            background: {t["scroll_handle_hover"]};
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
            background: transparent;
            width: 0px;
            border: none;
        }}
        QSplitter::handle {{
            background-color: {t["divider"]};
        }}
        QSplitter::handle:horizontal {{
            width: 1px;
        }}
        QSplitter::handle:vertical {{
            height: 1px;
        }}
    """


def make_divider(vertical: bool = False) -> QFrame:
    """Create a crisp 1px theme-aware hairline divider."""
    line = QFrame()
    line.setObjectName("VSubDivider")
    if vertical:
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFixedWidth(1)
    else:
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFixedHeight(1)
    return line


class _Dot(QWidget):
    def __init__(self, color_hex: str, size: int = 8, parent=None) -> None:
        super().__init__(parent)
        self._color = QColor(color_hex)
        self.setFixedSize(size, size)

    def set_color(self, color_hex: str) -> None:
        self._color = QColor(color_hex)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        p.drawEllipse(0, 0, self.width(), self.height())
        p.end()


class StatusDot(QWidget):
    """Minimal flat status indicator: 8px colored dot + crisp label text."""

    def __init__(self, text: str = "就绪", kind: str = "ok", parent=None) -> None:
        super().__init__(parent)
        self._kind = kind
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._dot = _Dot(tokens().get(kind, tokens()["neutral"]), 8, self)
        self._label = QLabel(text, self)
        self._label.setStyleSheet(self._label_css(kind))
        row.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self._label, 0, Qt.AlignmentFlag.AlignVCenter)

    @staticmethod
    def _label_css(kind: str) -> str:
        t = tokens()
        col = t["text"] if kind in ("ok", "info", "warn", "err") else t["text_sec"]
        return f"color: {col}; font-size: 12px; font-weight: 600; background: transparent;"

    def set_status(self, text: str, kind: str = "neutral") -> None:
        self._kind = kind
        t = tokens()
        self._dot.set_color(t.get(kind, t["neutral"]))
        self._label.setText(text)
        self._label.setStyleSheet(self._label_css(kind))

    def refresh_theme(self) -> None:
        self.set_status(self._label.text(), self._kind)


def load_app_icon(size: int = 128) -> QIcon:
    """Render the vector app icon crisply as a QIcon."""
    if ICON_SVG_PATH.is_file():
        renderer = QSvgRenderer(str(ICON_SVG_PATH))
        if renderer.isValid():
            pm = QPixmap(size, size)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            renderer.render(p)
            p.end()
            return QIcon(pm)
    return QIcon()


def style_seg_button(btn: QWidget, active: bool, dark: bool | None = None) -> None:
    """Apply explicit high-contrast segmented toggle QSS so FluentStyleSheet never wipes it."""
    t = tokens(dark)
    is_dark = isDarkTheme() if dark is None else bool(dark)
    has_icon = bool(btn.property("hasIcon")) or (hasattr(btn, "icon") and not btn.icon().isNull())
    pad = "5px 14px 5px 36px" if has_icon else "5px 14px"
    btn.setProperty("role", "seg")
    btn.setProperty("active", "true" if active else "false")
    if active:
        active_bg = "rgba(232, 93, 42, 0.22)" if is_dark else "rgba(217, 80, 30, 0.14)"
        active_hover = "rgba(232, 93, 42, 0.30)" if is_dark else "rgba(217, 80, 30, 0.20)"
        btn.setStyleSheet(
            f"PushButton {{ background-color: {active_bg}; color: {t['text']}; "
            f"border: 1.5px solid {t['accent']}; border-radius: 6px; padding: {pad}; "
            f"font-size: 12px; font-weight: 700; }}"
            f"PushButton:hover {{ background-color: {active_hover}; border-color: {t['accent_hover']}; color: {t['text']}; }}"
        )
    else:
        btn.setStyleSheet(
            f"PushButton {{ background-color: transparent; color: {t['text_sec']}; "
            f"border: 1px solid transparent; border-radius: 6px; padding: {pad}; "
            f"font-size: 12px; font-weight: 500; }}"
            f"PushButton:hover {{ background-color: {t['surface_hover']}; color: {t['text']}; }}"
        )
    btn.update()


def attach_hover_tip(
    widget: QWidget,
    tip_text: str,
    position: ToolTipPosition = ToolTipPosition.TOP,
) -> QWidget:
    """Attach a fast, theme-aware Fluent hover tooltip directly to a widget."""
    widget.setToolTip(tip_text)
    if not getattr(widget, "_vsub_tip_filter", None):
        flt = ToolTipFilter(widget, showDelay=120, position=position)
        widget.installEventFilter(flt)
        widget._vsub_tip_filter = flt  # type: ignore[attr-defined]
    return widget


def make_info_tip(tip_text: str, parent: QWidget | None = None) -> QLabel:
    """Create a subtle 16x16 circular '?' badge whose explanation appears only on hover."""
    lbl = QLabel("?", parent)
    lbl.setObjectName("VSubInfoTip")
    lbl.setFixedSize(16, 16)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setCursor(Qt.CursorShape.WhatsThisCursor)
    attach_hover_tip(lbl, tip_text, position=ToolTipPosition.TOP)
    return lbl


def status_pill_style(kind: str = "neutral") -> str:
    """Kept for backwards compatibility; returns high-contrast inline badge CSS."""
    t = tokens()
    fg_map = {
        "ok": t["ok"],
        "warn": t["warn"],
        "err": t["err"],
        "info": t["info"],
        "neutral": t["text_sec"],
    }
    fg = fg_map.get(kind, t["text_sec"])
    return f"color: {fg}; font-size: 12px; font-weight: 600; background: transparent; border: none;"
