"""Frameless, transparent, always-on-top floating subtitle window with reliable Win32 click-through.

Key design guarantees (fixing all legacy Electron/Tkinter overlay bugs):
  1. Single paint engine (SubtitlePainter) shared with the settings preview.
  2. Single resize/clamp path (_update_geometry) — never races or collapses to 0.
  3. Reliable lock click-through via Win32 WS_EX_TRANSPARENT + 50ms QCursor.pos() hover-peek
     over the lock pill, so users can ALWAYS hover and physically click "解锁".
  4. Never invisible when unlocked & empty (shows a subtle ready hint).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import os
import time
from typing import Any

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QCursor,
    QGuiApplication,
    QMouseEvent,
    QPainter,
    QWheelEvent,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QWidget

from ..core.srt import SubtitleIndex, format_short_time
from .overlay_painter import SubtitlePainter
from .theme import build_window_qss

_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020

if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.GetWindowLongW.restype = ctypes.c_long
    _user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    _user32.SetWindowLongW.restype = ctypes.c_long
    _user32.SetWindowPos.argtypes = [
        wintypes.HWND, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.UINT,
    ]
    _user32.SetWindowPos.restype = wintypes.BOOL
else:
    _user32 = None


def clamp_rect_to_screen(x: int | None, y: int | None, w: int, h: int) -> QRect:
    """Clamp overlay bounds to the nearest monitor's availableGeometry (DPI/multi-monitor safe)."""
    w = max(320, min(2400, int(w)))
    h = max(68, min(600, int(h)))
    screens = QGuiApplication.screens()
    if not screens:
        return QRect(x or 200, y or 600, w, h)

    if x is not None and y is not None:
        center = QPoint(int(x) + w // 2, int(y) + h // 2)
        target = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
    else:
        target = QGuiApplication.primaryScreen()

    geo = target.availableGeometry()
    w = min(w, max(320, geo.width() - 16))
    if x is None or y is None:
        nx = geo.left() + (geo.width() - w) // 2
        ny = geo.bottom() - h - 72
    else:
        nx = max(geo.left(), min(int(x), geo.right() - w + 1))
        ny = max(geo.top(), min(int(y), geo.bottom() - h + 1))
    return QRect(nx, ny, w, h)


class SubtitleOverlay(QWidget):
    """Real desktop floating subtitle overlay window."""

    styleChanged = Signal(dict)      # emitted when user tweaks style via overlay (lock, wheel, menu, pos)
    visibilityChanged = Signal(bool)

    def __init__(self, style: dict[str, Any] | None = None, parent=None) -> None:
        super().__init__(parent)
        self._style: dict[str, Any] = dict(style or {})
        self._cur_text = ""
        self._next_text = ""
        self._locked = bool(self._style.get("locked", False))
        self._locked_hover_area = False
        self._peeking = False
        self._hover_lock = False
        self._lock_rect = QRectF()
        self._dragging = False
        self._drag_offset = QPoint()

        # Standalone SRT playback clock (used when "仅开悬浮字幕" or no player driving it)
        self._index = SubtitleIndex()
        self._offset_ms = 0
        self._standalone_playing = False
        self._standalone_pos = 0.0
        self._standalone_t0 = 0.0
        self._hovered_window = False
        self._standalone_timer = QTimer(self)
        self._standalone_timer.setInterval(80)
        self._standalone_timer.timeout.connect(self._tick_standalone)

        self.setObjectName("VSubFlowSubtitleOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)
        self._build_mini_bar()
        self._apply_window_flags(show_again=False)

        # Debounce position persistence while dragging
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(250)
        self._save_timer.timeout.connect(self._emit_pos)

        # 50ms hover-peek watcher when locked (bypasses WS_EX_TRANSPARENT hit-test limitation)
        self._peek_timer = QTimer(self)
        self._peek_timer.setInterval(50)
        self._peek_timer.timeout.connect(self._poll_lock_hover)

        self._update_geometry(center_if_unset=True)

    # ────────────────── Hover Mini Transport Bar ──────────────────

    def _build_mini_bar(self) -> None:
        bar = QWidget(self)
        bar.setObjectName("OverlayMiniBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar.setStyleSheet(
            "QWidget#OverlayMiniBar { background-color: rgba(15, 17, 23, 224);"
            " border: 1px solid rgba(255, 255, 255, 42); border-radius: 12px; }"
            "QPushButton { background: transparent; color: #F4F5F7; border: none;"
            " border-radius: 8px; padding: 2px 7px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: rgba(232, 93, 42, 200); color: #FFFFFF; }"
            "QLabel { color: #CBD5E1; font-family: Consolas; font-size: 11px; background: transparent; }"
        )
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(8, 2, 8, 2)
        hl.setSpacing(4)

        self._mb_play = QPushButton("▶ 播放", bar)
        self._mb_play.clicked.connect(self.toggle_standalone_play)
        mb_back = QPushButton("-5s", bar)
        mb_back.clicked.connect(lambda: self.seek_standalone(-5.0))
        mb_fwd = QPushButton("+5s", bar)
        mb_fwd.clicked.connect(lambda: self.seek_standalone(5.0))
        mb_off_m = QPushButton("偏移-0.5s", bar)
        mb_off_m.clicked.connect(lambda: self._bump_offset(-500))
        mb_off_p = QPushButton("偏移+0.5s", bar)
        mb_off_p.clicked.connect(lambda: self._bump_offset(500))
        self._mb_time = QLabel("00:00 / 00:00", bar)

        for w in (self._mb_play, mb_back, mb_fwd, self._mb_time, mb_off_m, mb_off_p):
            hl.addWidget(w)

        bar.adjustSize()
        bar.hide()
        self._mini_bar = bar

    def _position_mini_bar(self) -> None:
        if not hasattr(self, "_mini_bar"):
            return
        self._mini_bar.adjustSize()
        # Dock at top-left (same row as top-right lock pill) so bottom subtitle lines are never covered
        self._mini_bar.move(10, 9)

    def _top_inset(self) -> float:
        can_show = self._hovered_window and (not self._locked) and len(self._index) > 0
        return 26.0 if can_show else 0.0

    def _refresh_mini_bar_vis(self) -> None:
        if not hasattr(self, "_mini_bar"):
            return
        can_show = self._hovered_window and (not self._locked) and len(self._index) > 0
        if can_show:
            self._update_mini_bar_text()
            self._update_geometry(center_if_unset=False)
            self._position_mini_bar()
            self._mini_bar.show()
            self._mini_bar.raise_()
        else:
            self._mini_bar.hide()
            self._update_geometry(center_if_unset=False)
        self.update()

    def _update_mini_bar_text(self) -> None:
        if not hasattr(self, "_mini_bar"):
            return
        total = self._index.cues[-1].end if self._index.cues else 0.0
        self._mb_play.setText("⏸ 暂停" if self._standalone_playing else "▶ 播放")
        self._mb_time.setText(f"{format_short_time(self._standalone_pos)} / {format_short_time(total)}")

    def _bump_offset(self, delta_ms: int) -> None:
        self._offset_ms += delta_ms
        self._apply_time_to_text(self._standalone_pos)
        self.styleChanged.emit({"subtitle_offset_ms_delta": delta_ms})

    # ────────────────── Standalone Clock ──────────────────

    @property
    def is_standalone_playing(self) -> bool:
        return self._standalone_playing

    def start_standalone(self) -> None:
        if len(self._index) == 0:
            return
        self._standalone_playing = True
        self._standalone_t0 = time.monotonic() - self._standalone_pos
        if not self._standalone_timer.isActive():
            self._standalone_timer.start()
        self._apply_time_to_text(self._standalone_pos)
        self._update_mini_bar_text()

    def pause_standalone(self) -> None:
        if self._standalone_playing:
            self._standalone_pos = max(0.0, time.monotonic() - self._standalone_t0)
        self._standalone_playing = False
        self._standalone_timer.stop()
        self._update_mini_bar_text()

    def toggle_standalone_play(self) -> None:
        if self._standalone_playing:
            self.pause_standalone()
        else:
            self.start_standalone()

    def set_standalone_time(self, seconds: float) -> None:
        total = self._index.cues[-1].end if self._index.cues else 0.0
        self._standalone_pos = max(0.0, min(total, float(seconds)) if total > 0 else float(seconds))
        self._standalone_t0 = time.monotonic() - self._standalone_pos
        self._apply_time_to_text(self._standalone_pos)
        self._update_mini_bar_text()

    def seek_standalone(self, delta_sec: float) -> None:
        self.set_standalone_time(self._standalone_pos + delta_sec)

    def _tick_standalone(self) -> None:
        if not self._standalone_playing or not self.isVisible():
            return
        pos = max(0.0, time.monotonic() - self._standalone_t0)
        total = self._index.cues[-1].end if self._index.cues else 0.0
        if total > 0 and pos > total + 1.0:
            self.pause_standalone()
            return
        self._standalone_pos = pos
        self._apply_time_to_text(pos)
        self._update_mini_bar_text()

    def _apply_time_to_text(self, seconds: float) -> None:
        if len(self._index) == 0:
            return
        cur, nxt, _idx = self._index.text_at(seconds, offset_ms=self._offset_ms)
        self.set_text(cur, nxt)

    # ────────────────── Public API ──────────────────

    @property
    def is_locked(self) -> bool:
        return self._locked

    def get_style(self) -> dict[str, Any]:
        return dict(self._style)

    def apply_style(self, style: dict[str, Any], emit: bool = False) -> None:
        old_topmost = bool(self._style.get("topmost", True))
        self._style.update(style)
        if "locked" in style:
            self._locked = bool(style["locked"])
            if not self._locked:
                self._locked_hover_area = False
                self._peeking = False
                self._hover_lock = False
        new_topmost = bool(self._style.get("topmost", True))
        if old_topmost != new_topmost:
            self._apply_window_flags(show_again=self.isVisible())
        self._sync_win32_click_through()
        self._sync_peek_timer()
        self._update_geometry(center_if_unset=False)
        self.update()
        if emit:
            self.styleChanged.emit(dict(style))

    def set_text(self, cur_text: str, next_text: str = "") -> None:
        c = (cur_text or "").strip()
        n = (next_text or "").strip()
        if c == self._cur_text and n == self._next_text:
            return
        self._cur_text = c
        self._next_text = n
        self._update_geometry(center_if_unset=False)
        self.update()

    def load_srt(self, srt_path: str) -> int:
        count = self._index.load_file(srt_path)
        self._update_mini_bar_text()
        self._refresh_mini_bar_vis()
        return count

    def set_subtitle_index(self, index: SubtitleIndex) -> None:
        self._index = index
        self._update_mini_bar_text()

    def set_offset_ms(self, offset_ms: int) -> None:
        self._offset_ms = int(offset_ms)
        self._apply_time_to_text(self._standalone_pos)

    def sync_time(self, seconds: float) -> None:
        if len(self._index) == 0:
            return
        # External player clock takes precedence over standalone timer
        if self._standalone_playing:
            self.pause_standalone()
        self._standalone_pos = max(0.0, float(seconds))
        self._apply_time_to_text(seconds)
        self._update_mini_bar_text()

    def set_locked(self, locked: bool, emit: bool = True) -> None:
        self._locked = bool(locked)
        self._style["locked"] = self._locked
        self._locked_hover_area = False
        self._peeking = False
        self._hover_lock = False
        self._sync_win32_click_through()
        self._sync_peek_timer()
        self._refresh_mini_bar_vis()
        self.update()
        if emit:
            self.styleChanged.emit({"locked": self._locked})

    def show_overlay(self) -> None:
        self._update_geometry(center_if_unset=True)
        self.show()
        self.raise_()
        self._sync_win32_click_through()
        self._sync_peek_timer()
        self._update_mini_bar_text()
        self.update()
        self.visibilityChanged.emit(True)

    def hide_overlay(self) -> None:
        self._peek_timer.stop()
        self.pause_standalone()
        self._locked_hover_area = False
        self._peeking = False
        self._hover_lock = False
        self._hovered_window = False
        self._refresh_mini_bar_vis()
        self.hide()
        self.visibilityChanged.emit(False)

    def toggle_overlay(self) -> bool:
        if self.isVisible():
            self.hide_overlay()
            return False
        self.show_overlay()
        return True

    def reset_position(self) -> None:
        self._style["x"] = None
        self._style["y"] = None
        self._update_geometry(center_if_unset=True)
        self._emit_pos()

    # ────────────────── Win32 & Geometry ──────────────────

    def _apply_window_flags(self, show_again: bool) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if bool(self._style.get("topmost", True)):
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        if show_again:
            self.show()
            self.raise_()
        self._sync_win32_click_through()

    def _sync_win32_click_through(self) -> None:
        if _user32 is None:
            return
        try:
            hwnd = int(self.winId())
            if not hwnd:
                return
            ex = _user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
            ex |= (_WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE)
            if bool(self._style.get("topmost", True)):
                ex |= _WS_EX_TOPMOST
            else:
                ex &= ~_WS_EX_TOPMOST
            if self._locked and not self._peeking:
                ex |= _WS_EX_TRANSPARENT
            else:
                ex &= ~_WS_EX_TRANSPARENT
            _user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, ex)
            _user32.SetWindowPos(
                hwnd, None, 0, 0, 0, 0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE | _SWP_FRAMECHANGED,
            )
        except Exception:
            pass

    def _sync_peek_timer(self) -> None:
        if self.isVisible() and self._locked:
            if not self._peek_timer.isActive():
                self._peek_timer.start()
        else:
            self._peek_timer.stop()

    def _poll_lock_hover(self) -> None:
        if not self.isVisible() or not self._locked:
            self._peek_timer.stop()
            return
        local = self.mapFromGlobal(QCursor.pos())
        in_area = self.rect().contains(local)
        over_btn = (
            in_area
            and (not self._lock_rect.isEmpty())
            and self._lock_rect.adjusted(-12, -10, 12, 10).contains(local)
        )
        changed = False
        if in_area != self._locked_hover_area:
            self._locked_hover_area = in_area
            changed = True
        if over_btn != self._peeking or over_btn != self._hover_lock:
            self._peeking = over_btn
            self._hover_lock = over_btn
            self._sync_win32_click_through()
            self.setCursor(Qt.CursorShape.PointingHandCursor if over_btn else Qt.CursorShape.ArrowCursor)
            changed = True
        if changed:
            self.update()

    def _update_geometry(self, center_if_unset: bool) -> None:
        target_w = int(self._style.get("width") or 1040)
        target_w = max(320, min(2400, target_w))
        target_h = SubtitlePainter.measure_height(
            self._cur_text, self._next_text, self._style, target_w,
            locked=self._locked, top_inset=self._top_inset(),
        )
        sx = self._style.get("x")
        sy = self._style.get("y")
        if not center_if_unset and (sx is None or sy is None):
            sx, sy = self.x(), self.y()
        rect = clamp_rect_to_screen(sx, sy, target_w, target_h)
        if self.geometry() != rect:
            self.setGeometry(rect)
        self._position_mini_bar()

    def _emit_pos(self) -> None:
        self._style["x"] = self.x()
        self._style["y"] = self.y()
        self.styleChanged.emit({"x": self.x(), "y": self.y()})

    # ────────────────── Qt Events ──────────────────

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        res = SubtitlePainter.paint(
            painter,
            QRectF(self.rect()),
            self._cur_text,
            self._next_text,
            self._style,
            locked=self._locked,
            hover_lock=self._hover_lock,
            peeking=self._peeking,
            top_inset=self._top_inset(),
            reveal_lock=(not self._locked) or self._locked_hover_area,
        )
        self._lock_rect = res.lock_btn_rect
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            if not self._lock_rect.isEmpty() and self._lock_rect.adjusted(-6, -6, 6, 6).contains(pos):
                self.set_locked(not self._locked, emit=True)
                event.accept()
                return
            if not self._locked:
                self._dragging = True
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.set_locked(not self._locked, emit=True)
            event.accept()
            return
        elif event.button() == Qt.MouseButton.RightButton:
            self._open_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._dragging and not self._locked:
            new_tl = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_tl)
            self._save_timer.start()
            event.accept()
            return
        over = not self._lock_rect.isEmpty() and self._lock_rect.adjusted(-6, -6, 6, 6).contains(pos)
        if over != self._hover_lock:
            self._hover_lock = over
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if over
                else (Qt.CursorShape.ArrowCursor if self._locked else Qt.CursorShape.OpenHandCursor)
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            rect = clamp_rect_to_screen(self.x(), self.y(), self.width(), self.height())
            self.move(rect.topLeft())
            self._save_timer.start()
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def enterEvent(self, event) -> None:
        self._hovered_window = True
        self._refresh_mini_bar_vis()
        super().enterEvent(event)

    def leaveEvent(self, _event) -> None:
        self._hovered_window = False
        self._refresh_mini_bar_vis()
        if not self._locked and self._hover_lock:
            self._hover_lock = False
            self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._locked:
            return
        delta = 2 if event.angleDelta().y() > 0 else -2
        cur = int(round(float(self._style.get("fontSize") or 30)))
        nxt = max(12, min(96, cur + delta))
        if nxt != cur:
            self.apply_style({"fontSize": nxt}, emit=True)
        event.accept()

    def _open_context_menu(self, global_pos: QPoint) -> None:
        qss = build_window_qss()
        menu = QMenu(self)
        menu.setStyleSheet(qss)
        act_lock = QAction("解锁悬浮窗" if self._locked else "锁定（鼠标穿透）", menu)
        act_lock.triggered.connect(lambda: self.set_locked(not self._locked, emit=True))
        menu.addAction(act_lock)

        act_top = QAction("始终置顶", menu)
        act_top.setCheckable(True)
        act_top.setChecked(bool(self._style.get("topmost", True)))
        act_top.triggered.connect(lambda checked: self.apply_style({"topmost": checked}, emit=True))
        menu.addAction(act_top)

        act_tr = QAction("背景全透明", menu)
        act_tr.setCheckable(True)
        act_tr.setChecked(bool(self._style.get("bgTransparent", False)))
        act_tr.triggered.connect(lambda checked: self.apply_style({"bgTransparent": checked}, emit=True))
        menu.addAction(act_tr)

        act_next = QAction("显示下一句", menu)
        act_next.setCheckable(True)
        act_next.setChecked(bool(self._style.get("showNext", True)))
        act_next.triggered.connect(lambda checked: self.apply_style({"showNext": checked}, emit=True))
        menu.addAction(act_next)

        menu.addSeparator()
        if len(self._index) > 0:
            act_sp = QAction("暂停独立字幕" if self._standalone_playing else "独立播放字幕", menu)
            act_sp.triggered.connect(self.toggle_standalone_play)
            menu.addAction(act_sp)
            act_sb = QAction("快退 5 秒", menu)
            act_sb.triggered.connect(lambda: self.seek_standalone(-5.0))
            menu.addAction(act_sb)
            act_sf = QAction("快进 5 秒", menu)
            act_sf.triggered.connect(lambda: self.seek_standalone(5.0))
            menu.addAction(act_sf)
            act_om = QAction("字幕提前 0.5s", menu)
            act_om.triggered.connect(lambda: self._bump_offset(-500))
            menu.addAction(act_om)
            act_op = QAction("字幕延后 0.5s", menu)
            act_op.triggered.connect(lambda: self._bump_offset(500))
            menu.addAction(act_op)
            menu.addSeparator()
        act_up = QAction("字号增大 (+2)", menu)
        act_up.triggered.connect(
            lambda: self.apply_style({"fontSize": min(96, int(self._style.get("fontSize") or 30) + 2)}, emit=True)
        )
        menu.addAction(act_up)
        act_dn = QAction("字号减小 (-2)", menu)
        act_dn.triggered.connect(
            lambda: self.apply_style({"fontSize": max(12, int(self._style.get("fontSize") or 30) - 2)}, emit=True)
        )
        menu.addAction(act_dn)

        pos_menu = menu.addMenu("下句位置")
        pos_menu.setStyleSheet(qss)
        for key, label in (("bottom", "下方"), ("top", "上方"), ("left", "左侧"), ("right", "右侧")):
            a = QAction(label, pos_menu)
            a.setCheckable(True)
            a.setChecked(str(self._style.get("nextPos") or "bottom") == key)
            a.triggered.connect(lambda _c, k=key: self.apply_style({"nextPos": k}, emit=True))
            pos_menu.addAction(a)

        menu.addSeparator()
        act_reset = QAction("重置位置", menu)
        act_reset.triggered.connect(self.reset_position)
        menu.addAction(act_reset)

        act_hide = QAction("收回悬浮字幕条", menu)
        act_hide.triggered.connect(self.hide_overlay)
        menu.addAction(act_hide)
        menu.exec(global_pos)
