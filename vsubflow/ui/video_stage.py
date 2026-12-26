"""Commercial-grade on-video subtitle canvas & dark-studio audio stage.

Renders crisp QPainterPath vector-stroked subtitles directly over QGraphicsVideoItem
inside a QGraphicsView/QGraphicsScene, with 1080p-referenced WYSIWYG scaling, vertical
drag-to-adjust marginV, drag-and-drop media/subtitle loading, double-click play/pause,
and a sleek animated dark-studio Audio Stage for pure audio playback.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsSceneHoverEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QVBoxLayout,
    QWidget,
)

from ..core.srt import split_bilingual

_SUPPORTED_DROP_EXTS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".wmv", ".ts", ".m4v",
    ".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".opus", ".wma",
    ".srt",
}

_FALLBACK_STYLE: dict[str, Any] = {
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


def _as_float(v: Any, default: float, lo: float, hi: float) -> float:
    try:
        n = float(v)
        if n != n:
            return default
        return max(lo, min(hi, n))
    except (TypeError, ValueError):
        return default


def _safe_color(v: Any, fallback: str) -> QColor:
    c = QColor(str(v or fallback))
    return c if c.isValid() else QColor(fallback)


def _resolve_font_family(name: Any) -> str:
    s = str(name or "Microsoft YaHei UI").strip()
    if s in ("思源黑体", "Source Han Sans", "Noto Sans CJK"):
        return "Source Han Sans SC"
    return s or "Microsoft YaHei UI"


def _make_font(family: str, px: float, bold: bool) -> QFont:
    font = QFont(family)
    font.setPixelSize(max(9, int(round(px))))
    font.setBold(bold)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def _filter_bilingual(text: str, mode: str) -> tuple[str, str]:
    """Consistent bilingual filter matching ass_export.filter_cue_text."""
    primary, secondary = split_bilingual(text)
    m = (mode or "both").strip().lower()
    if m == "zh":
        return primary, ""
    if m == "orig":
        return (secondary or primary), ""
    return primary, secondary


def _wrap_text(text: str, fm: QFontMetricsF, max_w: float) -> list[str]:
    if not text:
        return []
    limit = max(48.0, max_w)
    lines: list[str] = []
    for para in text.replace("\r\n", "\n").split("\n"):
        para = para.strip()
        if not para:
            continue
        cur = ""
        for ch in para:
            trial = cur + ch
            if cur and fm.horizontalAdvance(trial) > limit:
                lines.append(cur)
                cur = ch
            else:
                cur = trial
        if cur:
            lines.append(cur)
    return lines


def _draw_stroked_text(
    painter: QPainter,
    x: float,
    baseline_y: float,
    text: str,
    font: QFont,
    fill_color: QColor,
    outline_color: QColor,
    outline_w: float,
    shadow_px: float,
) -> None:
    """Draw anti-aliased vector text with drop shadow and round-join stroke."""
    path = QPainterPath()
    path.addText(QPointF(x, baseline_y), font, text)

    if shadow_px > 0.1:
        sp = QPainterPath()
        sp.addText(QPointF(x + shadow_px, baseline_y + shadow_px), font, text)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 180))
        painter.drawPath(sp)

    if outline_w > 0.05:
        pen = QPen(outline_color, outline_w * 2.0)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill_color)
    painter.drawPath(path)


def _layout_subtitle_lines(
    cur_text: str,
    style: dict[str, Any],
    max_w: float,
    scale: float,
) -> tuple[list[tuple[str, QFont, QFontMetricsF, QColor, float, float, float]], float, float]:
    """Build wrapped styled line tuples for primary + secondary cue lines."""
    mode = str(style.get("bilingualMode") or "both")
    p_text, s_text = _filter_bilingual(cur_text, mode)
    if not p_text and not s_text:
        return [], 0.0, 0.0

    fam = _resolve_font_family(style.get("fontFamily"))
    weight_str = str(style.get("fontWeight") or "bold").lower()
    is_bold = weight_str in ("bold", "加粗", "700", "600", "semibold")

    base_size = _as_float(style.get("fontSize"), 34.0, 14.0, 96.0)
    sec_ratio = _as_float(style.get("secondaryScale"), 74.0, 40.0, 120.0) / 100.0
    outline_w = _as_float(style.get("outlineWidth"), 3.0, 0.0, 8.0) * scale
    shadow_px = _as_float(style.get("shadow"), 2.0, 0.0, 10.0) * scale

    fg = _safe_color(style.get("color"), "#FFFFFF")
    sfg = _safe_color(style.get("secondaryColor"), "#DCE1EB")

    p_px = max(11.0, base_size * scale)
    s_px = max(10.0, p_px * sec_ratio)

    entries: list[tuple[str, QFont, QFontMetricsF, QColor, float, float, float]] = []
    max_line_w = 0.0
    total_h = 0.0

    if p_text:
        f_p = _make_font(fam, p_px, is_bold)
        fm_p = QFontMetricsF(f_p)
        lh_p = fm_p.height() * 1.18
        for ln in _wrap_text(p_text, fm_p, max_w):
            w = fm_p.horizontalAdvance(ln)
            max_line_w = max(max_line_w, w)
            entries.append((ln, f_p, fm_p, fg, outline_w, shadow_px, lh_p))
            total_h += lh_p

    if s_text:
        if entries:
            total_h += max(2.0, p_px * 0.14)
        f_s = _make_font(fam, s_px, False)
        fm_s = QFontMetricsF(f_s)
        lh_s = fm_s.height() * 1.16
        for ln in _wrap_text(s_text, fm_s, max_w):
            w = fm_s.horizontalAdvance(ln)
            max_line_w = max(max_line_w, w)
            entries.append((ln, f_s, fm_s, sfg, outline_w * 0.78, shadow_px * 0.78, lh_s))
            total_h += lh_s

    return entries, max_line_w, total_h


class _EmptyStageItem(QGraphicsItem):
    """Subtle dark-studio placeholder shown when no video/audio is loaded."""

    def __init__(self) -> None:
        super().__init__()
        self._rect = QRectF(0, 0, 640, 360)
        self.setZValue(1)

    def set_rect(self, rect: QRectF) -> None:
        self.prepareGeometryChange()
        self._rect = QRectF(rect)
        self.update()

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        w = self._rect.width()
        h = self._rect.height()
        if w < 20 or h < 20:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor("#0B0C10"))
        grad.setColorAt(1.0, QColor("#07080B"))
        painter.fillRect(self._rect, grad)

        # Subtle centered drop frame
        fw = min(380.0, w - 48.0)
        fh = min(148.0, h - 48.0)
        fx = (w - fw) / 2.0
        fy = (h - fh) / 2.0
        frame_rect = QRectF(fx, fy, fw, fh)

        pen = QPen(QColor("#262A36"), 1.2, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(QColor(255, 255, 255, 5))
        painter.drawRoundedRect(frame_rect, 12, 12)

        # Minimal play triangle badge
        cx = w / 2.0
        cy = fy + fh * 0.34
        r = 16.0
        painter.setPen(QPen(QColor(232, 93, 42, 150), 1.3))
        painter.setBrush(QColor(232, 93, 42, 22))
        painter.drawEllipse(QPointF(cx, cy), r, r)

        tri = QPainterPath()
        tri.moveTo(cx - 4.5, cy - 6.0)
        tri.lineTo(cx + 7.0, cy)
        tri.lineTo(cx - 4.5, cy + 6.0)
        tri.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#E85D2A"))
        painter.drawPath(tri)

        f1 = _make_font("Microsoft YaHei UI", 14, True)
        painter.setFont(f1)
        painter.setPen(QColor("#D7DCE5"))
        painter.drawText(
            QRectF(fx + 14, cy + 20, fw - 28, 26),
            Qt.AlignmentFlag.AlignCenter,
            "拖入视频、音频或字幕文件",
        )

        f2 = _make_font("Microsoft YaHei UI", 11.5, False)
        painter.setFont(f2)
        painter.setPen(QColor("#7D8596"))
        painter.drawText(
            QRectF(fx + 14, cy + 44, fw - 28, 22),
            Qt.AlignmentFlag.AlignCenter,
            "支持 MP4 · MKV · WEBM · MP3 · M4A · WAV · FLAC · SRT",
        )
        painter.restore()


class _SubtitleOverlayItem(QGraphicsItem):
    """WYSIWYG vector subtitle overlay rendered directly on top of QGraphicsVideoItem."""

    def __init__(
        self,
        on_margin_changed: Callable[[int], None],
        on_double_click: Callable[[], None],
    ) -> None:
        super().__init__()
        self._video_rect = QRectF(0, 0, 640, 360)
        self._cur_text = ""
        self._style: dict[str, Any] = dict(_FALLBACK_STYLE)
        self._hit_rect = QRectF()
        self._hovering = False
        self._dragging = False
        self._drag_moved = False
        self._drag_start_y = 0.0
        self._drag_start_margin = 48
        self._on_margin_changed = on_margin_changed
        self._on_double_click = on_double_click

        self.setZValue(10)
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    def set_video_rect(self, rect: QRectF) -> None:
        self.prepareGeometryChange()
        self._video_rect = QRectF(rect)
        self._recompute_hit_rect()
        self.update()

    def set_subtitle(self, cur_text: str) -> None:
        clean = (cur_text or "").strip()
        if clean == self._cur_text:
            return
        self._cur_text = clean
        self._recompute_hit_rect()
        self.update()

    def set_style(self, style: dict[str, Any]) -> None:
        self._style = dict(_FALLBACK_STYLE)
        self._style.update(style)
        self._recompute_hit_rect()
        self.update()

    def _scale(self) -> float:
        return max(0.28, self._video_rect.height() / 1080.0)

    def _compute_layout(self) -> tuple[
        list[tuple[str, QFont, QFontMetricsF, QColor, float, float, float]],
        QRectF,
        float,
        float,
        float,
    ]:
        if not self._cur_text or self._video_rect.width() < 40 or self._video_rect.height() < 40:
            return [], QRectF(), 0.0, 0.0, 0.0

        vr = self._video_rect
        scale = self._scale()
        pad_h = max(14.0, vr.width() * 0.045)
        avail_w = max(80.0, vr.width() - pad_h * 2.0)

        entries, max_lw, total_h = _layout_subtitle_lines(self._cur_text, self._style, avail_w, scale)
        if not entries:
            return [], QRectF(), 0.0, 0.0, 0.0

        base_px = max(11.0, _as_float(self._style.get("fontSize"), 34.0, 14.0, 96.0) * scale)
        box_pad_x = max(10.0, base_px * 0.48)
        box_pad_y = max(5.0, base_px * 0.24)

        box_w = min(avail_w, max_lw + box_pad_x * 2.0)
        box_h = total_h + box_pad_y * 2.0

        margin_v = _as_float(self._style.get("marginV"), 48.0, 10.0, 220.0)
        margin_px = margin_v * scale

        align = str(self._style.get("align") or "center").lower()
        if align in ("left", "左对齐"):
            bx = vr.left() + pad_h
        elif align in ("right", "右对齐"):
            bx = vr.right() - pad_h - box_w
        else:
            bx = vr.left() + (vr.width() - box_w) / 2.0

        by = vr.bottom() - margin_px - box_h
        # Keep strictly inside the visible video frame
        min_y = vr.top() + 8.0
        max_y = max(min_y, vr.bottom() - box_h - 4.0)
        by = max(min_y, min(max_y, by))

        box_rect = QRectF(bx, by, box_w, box_h)
        return entries, box_rect, box_pad_x, box_pad_y, scale

    def _recompute_hit_rect(self) -> None:
        _entries, box_rect, _px, _py, _sc = self._compute_layout()
        self._hit_rect = box_rect

    def boundingRect(self) -> QRectF:
        return self._video_rect

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        if not self._hit_rect.isEmpty():
            path.addRect(self._hit_rect.adjusted(-8, -8, 8, 8))
        return path

    def hoverEnterEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        if not self._hit_rect.isEmpty():
            self._hovering = True
            self.setCursor(Qt.CursorShape.SizeVerCursor)
            self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovering = False
        if not self._dragging:
            self.unsetCursor()
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._hit_rect.isEmpty():
            self._dragging = True
            self._drag_moved = False
            self._drag_start_y = event.scenePos().y()
            self._drag_start_margin = int(round(_as_float(self._style.get("marginV"), 48.0, 10.0, 220.0)))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            event.accept()
            return
        event.ignore()

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._dragging:
            dy = event.scenePos().y() - self._drag_start_y
            if abs(dy) >= 2.0:
                self._drag_moved = True
            if self._drag_moved:
                scale = self._scale()
                new_margin = int(round(self._drag_start_margin - (dy / max(0.15, scale))))
                new_margin = max(10, min(220, new_margin))
                if new_margin != int(round(_as_float(self._style.get("marginV"), 48.0, 10.0, 220.0))):
                    self._style["marginV"] = new_margin
                    self._recompute_hit_rect()
                    self.update()
                    self._on_margin_changed(new_margin)
            event.accept()
            return
        event.ignore()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.SizeVerCursor if self._hovering else Qt.CursorShape.ArrowCursor)
            self.update()
            event.accept()
            return
        event.ignore()

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        self._dragging = False
        self._on_double_click()
        event.accept()

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        entries, box_rect, box_pad_x, box_pad_y, scale = self._compute_layout()
        self._hit_rect = box_rect
        if not entries or box_rect.isEmpty():
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setClipRect(self._video_rect)

        bg_transparent = bool(self._style.get("bgTransparent", True))
        bg_alpha = _as_float(self._style.get("bgAlpha"), 55.0, 0.0, 100.0)
        bg_color = _safe_color(self._style.get("bgColor"), "#090A0D")
        outline_color = _safe_color(self._style.get("outlineColor"), "#000000")
        radius = _as_float(self._style.get("radius"), 10.0, 0.0, 32.0) * scale

        # Backdrop box when enabled
        if (not bg_transparent) and bg_alpha > 1.0:
            fill = QColor(bg_color)
            fill.setAlphaF(bg_alpha / 100.0)
            painter.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
            painter.setBrush(fill)
            painter.drawRoundedRect(box_rect, radius, radius)

        # Hover / Drag visual guide
        if self._dragging or self._hovering:
            guide_col = QColor("#E85D2A") if self._dragging else QColor(232, 93, 42, 160)
            painter.setPen(QPen(guide_col, 1.2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box_rect.adjusted(-2, -2, 2, 2), max(4.0, radius), max(4.0, radius))

        align = str(self._style.get("align") or "center").lower()
        inner_left = box_rect.left() + box_pad_x
        inner_w = max(20.0, box_rect.width() - box_pad_x * 2.0)

        y = box_rect.top() + box_pad_y
        prev_font_px: int | None = None
        for ln, font, fm, color, ow, sh, lh in entries:
            if prev_font_px is not None and font.pixelSize() != prev_font_px:
                y += max(2.0, prev_font_px * 0.14)
            lw = fm.horizontalAdvance(ln)
            if align in ("left", "左对齐"):
                x = inner_left
            elif align in ("right", "右对齐"):
                x = inner_left + max(0.0, inner_w - lw)
            else:
                x = inner_left + max(0.0, (inner_w - lw) / 2.0)
            _draw_stroked_text(painter, x, y + fm.ascent(), ln, font, color, outline_color, ow, sh)
            y += lh
            prev_font_px = font.pixelSize()

        # Margin pill badge while actively dragging
        if self._dragging:
            mv = int(round(_as_float(self._style.get("marginV"), 48.0, 10.0, 220.0)))
            badge_txt = f"底边距 {mv}px"
            bf = _make_font("Microsoft YaHei UI", 11.5, True)
            bfm = QFontMetricsF(bf)
            bw = bfm.horizontalAdvance(badge_txt) + 16.0
            bh = 22.0
            bx = box_rect.center().x() - bw / 2.0
            by = max(self._video_rect.top() + 6.0, box_rect.top() - bh - 6.0)
            brect = QRectF(bx, by, bw, bh)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#E85D2A"))
            painter.drawRoundedRect(brect, bh / 2.0, bh / 2.0)
            painter.setFont(bf)
            painter.setPen(QColor("#141519"))
            painter.drawText(brect, Qt.AlignmentFlag.AlignCenter, badge_txt)

        painter.restore()


class _AudioStageItem(QGraphicsItem):
    """Commercial dark-studio Audio Stage with warm radial glow, waveform, and styled lyrics."""

    BAR_COUNT = 37

    def __init__(self) -> None:
        super().__init__()
        self._rect = QRectF(0, 0, 640, 360)
        self._title = ""
        self._cur_text = ""
        self._next_text = ""
        self._style: dict[str, Any] = dict(_FALLBACK_STYLE)
        self._phase = 0.0
        self._playing = False
        self.setZValue(4)

    def set_rect(self, rect: QRectF) -> None:
        self.prepareGeometryChange()
        self._rect = QRectF(rect)
        self.update()

    def set_title(self, title: str) -> None:
        self._title = (title or "").strip()
        self.update()

    def set_subtitle(self, cur_text: str, next_text: str = "") -> None:
        c = (cur_text or "").strip()
        n = (next_text or "").strip()
        if c == self._cur_text and n == self._next_text:
            return
        self._cur_text = c
        self._next_text = n
        self.update()

    def set_style(self, style: dict[str, Any]) -> None:
        self._style = dict(_FALLBACK_STYLE)
        self._style.update(style)
        self.update()

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)
        self.update()

    def advance_phase(self, step: float = 0.14) -> None:
        self._phase += step
        self.update()

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        w = self._rect.width()
        h = self._rect.height()
        if w < 24 or h < 24:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setClipRect(self._rect)

        # 1. Deep studio gradient backdrop
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor("#0B0D12"))
        bg.setColorAt(0.55, QColor("#12151E"))
        bg.setColorAt(1.0, QColor("#08090C"))
        painter.fillRect(self._rect, bg)

        # 2. Subtle warm studio radial glow
        glow_center = QPointF(w * 0.5, h * 0.36)
        glow_r = max(120.0, min(w, h) * 0.62)
        radial = QRadialGradient(glow_center, glow_r)
        glow_alpha = 46 if self._playing else 30
        radial.setColorAt(0.0, QColor(232, 93, 42, glow_alpha))
        radial.setColorAt(0.5, QColor(232, 93, 42, glow_alpha // 3))
        radial.setColorAt(1.0, QColor(232, 93, 42, 0))
        painter.fillRect(self._rect, radial)

        # 3. Top badge: AUDIO STUDIO
        top_y = max(16.0, h * 0.08)
        badge_f = _make_font("Microsoft YaHei UI", 11, True)
        badge_fm = QFontMetricsF(badge_f)
        badge_txt = "AUDIO STUDIO · 纯音频模式"
        bw = badge_fm.horizontalAdvance(badge_txt) + 28.0
        bh = 24.0
        brect = QRectF((w - bw) / 2.0, top_y, bw, bh)
        painter.setPen(QPen(QColor(232, 93, 42, 90), 1.0))
        painter.setBrush(QColor(232, 93, 42, 22))
        painter.drawRoundedRect(brect, bh / 2.0, bh / 2.0)

        # Small live dot inside badge
        dot_col = QColor("#4ADE80") if self._playing else QColor("#E85D2A")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_col)
        painter.drawEllipse(QPointF(brect.left() + 12.0, brect.center().y()), 3.2, 3.2)

        painter.setFont(badge_f)
        painter.setPen(QColor("#E5E9F0"))
        painter.drawText(brect.adjusted(12, 0, -4, 0), Qt.AlignmentFlag.AlignCenter, badge_txt)

        # 4. Track Title
        title_y = brect.bottom() + max(10.0, h * 0.03)
        title_px = max(15.0, min(22.0, h * 0.052))
        tf = _make_font("Microsoft YaHei UI", title_px, True)
        tfm = QFontMetricsF(tf)
        raw_title = self._title or "未命名音频"
        elided_title = tfm.elidedText(raw_title, Qt.TextElideMode.ElideMiddle, max(120.0, w - 64.0))
        title_rect = QRectF(32.0, title_y, w - 64.0, tfm.height() + 6.0)
        painter.setFont(tf)
        painter.setPen(QColor("#F4F5F7"))
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, elided_title)

        # 5. Minimalist symmetric waveform bars
        wave_cy = title_rect.bottom() + max(28.0, h * 0.095)
        max_bar_h = max(24.0, min(58.0, h * 0.145))
        bar_w = 4.0
        bar_gap = 5.5
        n_bars = self.BAR_COUNT
        total_wave_w = n_bars * bar_w + (n_bars - 1) * bar_gap
        while total_wave_w > w - 48.0 and n_bars > 13:
            n_bars -= 4
            total_wave_w = n_bars * bar_w + (n_bars - 1) * bar_gap
        start_x = (w - total_wave_w) / 2.0
        mid_idx = (n_bars - 1) / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(n_bars):
            dist = abs(i - mid_idx) / max(1.0, mid_idx)
            envelope = math.cos(dist * math.pi * 0.48) ** 1.4
            if self._playing:
                osc = (
                    0.52
                    + 0.28 * math.sin(self._phase * 1.9 + i * 0.55)
                    + 0.20 * math.cos(self._phase * 2.7 - i * 0.9)
                )
                bar_h = max(6.0, max_bar_h * envelope * max(0.18, osc))
            else:
                static_wave = 0.28 + 0.16 * math.cos(i * 0.72)
                bar_h = max(5.0, max_bar_h * envelope * static_wave)

            bx = start_x + i * (bar_w + bar_gap)
            by = wave_cy - bar_h / 2.0

            # Warm coral center fading softly toward slate at outer edges
            mix = max(0.0, 1.0 - dist * 1.15)
            r = int(78 + (232 - 78) * mix)
            g = int(86 + (110 - 86) * mix)
            b = int(104 + (54 - 104) * mix)
            alpha = int(135 + 115 * mix)
            painter.setBrush(QColor(r, g, b, alpha))
            painter.drawRoundedRect(QRectF(bx, by, bar_w, bar_h), bar_w / 2.0, bar_w / 2.0)

        # 6. Synchronized Large Styled Lyrics Area
        lyrics_top = wave_cy + max_bar_h * 0.5 + max(18.0, h * 0.05)
        lyrics_bottom = h - max(18.0, h * 0.06)
        lyrics_h = max(60.0, lyrics_bottom - lyrics_top)
        pad_h = max(24.0, w * 0.07)
        avail_w = max(120.0, w - pad_h * 2.0)

        if self._cur_text:
            scale = max(0.45, min(1.05, h / 760.0))
            entries, max_lw, total_h = _layout_subtitle_lines(self._cur_text, self._style, avail_w, scale)
            if entries:
                base_px = max(14.0, _as_float(self._style.get("fontSize"), 34.0, 14.0, 96.0) * scale)
                box_pad_x = max(14.0, base_px * 0.52)
                box_pad_y = max(8.0, base_px * 0.28)
                box_w = min(avail_w, max_lw + box_pad_x * 2.0)
                box_h = total_h + box_pad_y * 2.0

                align = str(self._style.get("align") or "center").lower()
                if align in ("left", "左对齐"):
                    bx = pad_h
                elif align in ("right", "右对齐"):
                    bx = w - pad_h - box_w
                else:
                    bx = (w - box_w) / 2.0

                by = lyrics_top + max(0.0, (lyrics_h - box_h) * 0.36)
                box_rect = QRectF(bx, by, box_w, box_h)

                bg_transparent = bool(self._style.get("bgTransparent", True))
                bg_alpha = _as_float(self._style.get("bgAlpha"), 55.0, 0.0, 100.0)
                bg_color = _safe_color(self._style.get("bgColor"), "#090A0D")
                outline_color = _safe_color(self._style.get("outlineColor"), "#000000")
                radius = _as_float(self._style.get("radius"), 10.0, 0.0, 32.0) * scale

                if (not bg_transparent) and bg_alpha > 1.0:
                    fill = QColor(bg_color)
                    fill.setAlphaF(bg_alpha / 100.0)
                    painter.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
                    painter.setBrush(fill)
                    painter.drawRoundedRect(box_rect, radius, radius)

                inner_left = box_rect.left() + box_pad_x
                inner_w = max(20.0, box_rect.width() - box_pad_x * 2.0)
                y = box_rect.top() + box_pad_y
                prev_px: int | None = None
                for ln, font, fm, color, ow, sh, lh in entries:
                    if prev_px is not None and font.pixelSize() != prev_px:
                        y += max(2.0, prev_px * 0.14)
                    lw = fm.horizontalAdvance(ln)
                    if align in ("left", "左对齐"):
                        x = inner_left
                    elif align in ("right", "右对齐"):
                        x = inner_left + max(0.0, inner_w - lw)
                    else:
                        x = inner_left + max(0.0, (inner_w - lw) / 2.0)
                    _draw_stroked_text(painter, x, y + fm.ascent(), ln, font, color, outline_color, ow, sh)
                    y += lh
                    prev_px = font.pixelSize()

                # Subtle upcoming next lyric line below
                if self._next_text and (box_rect.bottom() + 24.0 < lyrics_bottom):
                    mode = str(self._style.get("bilingualMode") or "both")
                    np, ns = _filter_bilingual(self._next_text, mode)
                    nxt_line = np if np else ns
                    if nxt_line:
                        nf = _make_font(_resolve_font_family(self._style.get("fontFamily")), max(12.0, base_px * 0.56), False)
                        nfm = QFontMetricsF(nf)
                        elided_nxt = nfm.elidedText(nxt_line, Qt.TextElideMode.ElideRight, avail_w)
                        painter.setFont(nf)
                        painter.setPen(QColor(178, 186, 200, 145))
                        painter.drawText(
                            QRectF(pad_h, box_rect.bottom() + 10.0, avail_w, nfm.height() + 4.0),
                            Qt.AlignmentFlag.AlignCenter,
                            elided_nxt,
                        )
        else:
            hf = _make_font("Microsoft YaHei UI", 14, False)
            painter.setFont(hf)
            painter.setPen(QColor("#8D96A6"))
            hint_msg = self._next_text.replace("\n", " · ") if self._next_text else "播放时此处同步呈现大字歌词与字幕"
            painter.drawText(
                QRectF(pad_h, lyrics_top, avail_w, lyrics_h * 0.7),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                hint_msg,
            )

        painter.restore()


class _StageGraphicsView(QGraphicsView):
    """Internal borderless QGraphicsView supporting drag-drop and double-click."""

    fileDropped = Signal(str)
    doubleClicked = Signal()
    viewportResized = Signal(int, int)

    def __init__(self, scene: QGraphicsScene, parent=None) -> None:
        super().__init__(scene, parent)
        self._drag_active = False

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setStyleSheet("QGraphicsView { background-color: #08090B; border: none; }")
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setAcceptDrops(True)
        if self.viewport() is not None:
            self.viewport().setAcceptDrops(True)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        sz = event.size()
        self.viewportResized.emit(sz.width(), sz.height())

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        super().mouseDoubleClickEvent(event)
        if not event.isAccepted():
            self.doubleClicked.emit()
            event.accept()

    @staticmethod
    def _extract_valid_files(mime_data) -> list[str]:
        if not mime_data or not mime_data.hasUrls():
            return []
        found: list[str] = []
        for url in mime_data.urls():
            if url.isLocalFile():
                local = url.toLocalFile()
                p = Path(local)
                if p.is_file() and p.suffix.lower() in _SUPPORTED_DROP_EXTS:
                    found.append(str(p))
        return found

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._extract_valid_files(event.mimeData()):
            self._drag_active = True
            event.acceptProposedAction()
            self.viewport().update()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._extract_valid_files(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._drag_active = False
        self.viewport().update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_active = False
        files = self._extract_valid_files(event.mimeData())
        self.viewport().update()
        if files:
            event.acceptProposedAction()
            for f in files:
                self.fileDropped.emit(f)
        else:
            event.ignore()

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        if not self._drag_active:
            return
        sr = self.sceneRect()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(sr, QColor(232, 93, 42, 24))
        painter.setPen(QPen(QColor("#E85D2A"), 2.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(sr.adjusted(6, 6, -6, -6), 10, 10)

        f = _make_font("Microsoft YaHei UI", 14, True)
        painter.setFont(f)
        pill = QRectF(sr.center().x() - 120, sr.center().y() - 20, 240, 40)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 21, 25, 225))
        painter.drawRoundedRect(pill, 20, 20)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, "松开加载音视频或字幕")
        painter.restore()


class VideoSubtitleStage(QWidget):
    """Unified Video + On-Frame Subtitle Overlay + Dark-Studio Audio Stage widget."""

    fileDropped = Signal(str)
    marginChanged = Signal(int)
    doubleClicked = Signal()

    def __init__(self, style: dict[str, Any] | None = None, parent=None) -> None:
        super().__init__(parent)
        self._audio_mode = False
        self._has_media = False
        self._playing = False
        self._title = ""
        self._native_size = QSizeF(0.0, 0.0)
        self._video_rect = QRectF(0, 0, 640, 360)

        self.setAcceptDrops(True)
        self.setMinimumHeight(300)

        self._scene = QGraphicsScene(self)
        self._scene.setBackgroundBrush(QColor("#08090B"))

        self._video_item = QGraphicsVideoItem()
        self._video_item.setZValue(0)
        self._video_item.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)
        self._video_item.nativeSizeChanged.connect(self._on_native_size_changed)
        self._scene.addItem(self._video_item)

        self._empty_item = _EmptyStageItem()
        self._scene.addItem(self._empty_item)

        self._audio_item = _AudioStageItem()
        self._audio_item.setVisible(False)
        self._scene.addItem(self._audio_item)

        self._subtitle_item = _SubtitleOverlayItem(
            on_margin_changed=self.marginChanged.emit,
            on_double_click=self.doubleClicked.emit,
        )
        self._scene.addItem(self._subtitle_item)

        self._view = _StageGraphicsView(self._scene, self)
        self._view.fileDropped.connect(self.fileDropped.emit)
        self._view.doubleClicked.connect(self.doubleClicked.emit)
        self._view.viewportResized.connect(self._on_viewport_resized)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._view)

        # Smooth 25fps timer strictly active ONLY during playing audio mode
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(40)
        self._anim_timer.timeout.connect(self._on_anim_tick)

        if style:
            self.set_style(style)

        self._relayout_scene(max(1, self.width()), max(1, self.height()))

    # ────────────────── Public API ──────────────────

    def video_output(self) -> QGraphicsVideoItem:
        return self._video_item

    def is_audio_mode(self) -> bool:
        return self._audio_mode

    def set_has_media(self, has_media: bool, title: str = "") -> None:
        self._has_media = bool(has_media)
        if title:
            self._title = title
            self._audio_item.set_title(title)
        self._sync_visibility()

    def set_audio_mode(self, enabled: bool, title: str = "") -> None:
        self._audio_mode = bool(enabled)
        if title:
            self._title = title
        self._audio_item.set_title(self._title)
        if enabled:
            self._has_media = True
        self._sync_visibility()
        self._sync_anim_timer()
        self._relayout_scene(max(1, self._view.viewport().width()), max(1, self._view.viewport().height()))

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)
        self._audio_item.set_playing(self._playing)
        self._sync_anim_timer()

    def set_subtitle(self, cur_text: str, next_text: str = "") -> None:
        self._subtitle_item.set_subtitle(cur_text)
        self._audio_item.set_subtitle(cur_text, next_text)

    def set_style(self, style: dict[str, Any]) -> None:
        self._subtitle_item.set_style(style)
        self._audio_item.set_style(style)

    def stop_animations(self) -> None:
        self._playing = False
        self._anim_timer.stop()
        self._audio_item.set_playing(False)

    # ────────────────── Internal Layout & Animation ──────────────────

    def _sync_visibility(self) -> None:
        if self._audio_mode:
            self._video_item.setVisible(False)
            self._empty_item.setVisible(False)
            self._subtitle_item.setVisible(False)
            self._audio_item.setVisible(True)
        else:
            self._audio_item.setVisible(False)
            self._video_item.setVisible(self._has_media)
            self._empty_item.setVisible(not self._has_media)
            self._subtitle_item.setVisible(True)

    def _sync_anim_timer(self) -> None:
        if self._audio_mode and self._playing:
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            if self._anim_timer.isActive():
                self._anim_timer.stop()

    def _on_anim_tick(self) -> None:
        if self._audio_mode and self._playing:
            self._audio_item.advance_phase(0.14)
        else:
            self._anim_timer.stop()

    def _on_native_size_changed(self, size: QSizeF) -> None:
        self._native_size = QSizeF(size)
        if size.width() > 0 and size.height() > 0 and not self._audio_mode:
            self._has_media = True
            self._sync_visibility()
        vp = self._view.viewport()
        if vp is not None:
            self._relayout_scene(max(1, vp.width()), max(1, vp.height()))

    def _on_viewport_resized(self, vw: int, vh: int) -> None:
        self._relayout_scene(max(1, vw), max(1, vh))

    def _relayout_scene(self, vw: int, vh: int) -> None:
        full_rect = QRectF(0.0, 0.0, float(vw), float(vh))
        self._scene.setSceneRect(full_rect)
        self._view.resetTransform()

        self._empty_item.set_rect(full_rect)
        self._audio_item.set_rect(full_rect)

        nw = self._native_size.width()
        nh = self._native_size.height()
        if nw > 1.0 and nh > 1.0 and not self._audio_mode:
            scale = min(vw / nw, vh / nh)
            rw = nw * scale
            rh = nh * scale
            vx = (vw - rw) / 2.0
            vy = (vh - rh) / 2.0
            self._video_rect = QRectF(vx, vy, rw, rh)
        else:
            self._video_rect = full_rect

        self._video_item.setPos(self._video_rect.topLeft())
        self._video_item.setSize(self._video_rect.size())
        self._subtitle_item.set_video_rect(self._video_rect)
