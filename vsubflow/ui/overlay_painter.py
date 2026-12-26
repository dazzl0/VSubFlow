"""Shared QPainter subtitle renderer for both the real floating overlay and the live preview.

Uses QPainterPath for true anti-aliased vector text outlines (never pixel-jitter stamps),
supports bilingual cue splitting, 4 next-line layouts (bottom/top/left/right), alignment,
rounded translucent backdrop, optional top accent bar, drop shadow, and interactive lock pill.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
)

from ..core.srt import split_bilingual

PLACEHOLDER_CUR = "VSubFlow 悬浮字幕已就绪"
PLACEHOLDER_NEXT = "拖动任意位置调整 · 点击右上角锁定鼠标穿透"


@dataclass
class RenderResult:
    width: int
    height: int
    lock_btn_rect: QRectF


def _as_float(v: Any, default: float, lo: float, hi: float) -> float:
    try:
        n = float(v)
        if n != n:  # NaN
            return default
        return max(lo, min(hi, n))
    except (TypeError, ValueError):
        return default


def _as_int(v: Any, default: int, lo: int, hi: int) -> int:
    return int(round(_as_float(v, float(default), float(lo), float(hi))))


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
    font.setPixelSize(max(10, int(round(px))))
    font.setBold(bold)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def _wrap_text(text: str, fm: QFontMetricsF, max_w: float) -> list[str]:
    """Character-aware line wrap ideal for CJK + mixed Latin text."""
    if not text:
        return []
    limit = max(40.0, max_w)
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


@dataclass
class _Block:
    kind: str  # main | sub | next | next_sub | placeholder
    lines: list[str]
    font: QFont
    fm: QFontMetricsF
    color: QColor
    outline_color: QColor
    outline_w: float
    shadow: float
    line_h: float
    block_w: float
    block_h: float


def _filter_bilingual(text: str, mode: str) -> tuple[str, str]:
    """Filter bilingual cue text according to bilingualMode ('both' | 'zh' | 'orig')."""
    p, s = split_bilingual(text)
    m = str(mode or "both").strip().lower()
    if m == "zh":
        return p, ""
    if m == "orig":
        return (s or p), ""
    return p, s


class SubtitlePainter:
    """Stateless layout + paint engine shared by SubtitleOverlay and OverlayPreviewWidget."""

    LOCK_W = 64.0
    LOCK_H = 26.0
    LOCK_MARGIN = 10.0

    @classmethod
    def _build_blocks(
        cls,
        cur_text: str,
        next_text: str,
        style: dict[str, Any],
        avail_w: float,
        locked: bool,
    ) -> list[_Block]:
        fam = _resolve_font_family(style.get("fontFamily"))
        weight_str = str(style.get("fontWeight") or "bold").lower()
        is_bold = weight_str in ("bold", "加粗", "700", "600", "semibold")

        font_size = _as_float(style.get("fontSize"), 30.0, 12.0, 96.0)
        next_scale = _as_float(style.get("nextScale"), 72.0, 40.0, 120.0) / 100.0
        outline_w = _as_float(style.get("outlineWidth"), 3.0, 0.0, 8.0)
        shadow = _as_float(style.get("shadow"), 1.0, 0.0, 10.0)

        fg = _safe_color(style.get("color"), "#FFFFFF")
        nfg = _safe_color(style.get("nextColor"), "#C8CDD6")
        oc = _safe_color(style.get("outlineColor"), "#000000")

        show_cur = bool(style.get("showCur", True))
        show_next = bool(style.get("showNext", True))
        hide_empty = bool(style.get("hideEmpty", False))
        next_pos = str(style.get("nextPos") or "bottom").lower()

        raw_cur = (cur_text or "").strip() if show_cur else ""
        raw_nxt = (next_text or "").strip() if show_next else ""

        is_empty = not raw_cur and not raw_nxt
        if is_empty and not hide_empty and not locked:
            f_main = _make_font(fam, max(16.0, font_size * 0.78), is_bold)
            fm_main = QFontMetricsF(f_main)
            f_sub = _make_font(fam, max(12.0, font_size * 0.48), False)
            fm_sub = QFontMetricsF(f_sub)
            l1 = _wrap_text(PLACEHOLDER_CUR, fm_main, avail_w)
            l2 = _wrap_text(PLACEHOLDER_NEXT, fm_sub, avail_w)
            return [
                _Block(
                    "placeholder", l1, f_main, fm_main, QColor("#E2E8F0"),
                    oc, max(1.0, outline_w * 0.7), shadow * 0.5,
                    fm_main.height() * 1.15,
                    max((fm_main.horizontalAdvance(x) for x in l1), default=0.0),
                    len(l1) * fm_main.height() * 1.15,
                ),
                _Block(
                    "placeholder", l2, f_sub, fm_sub, QColor("#94A3B8"),
                    oc, max(0.0, outline_w * 0.4), 0.0,
                    fm_sub.height() * 1.15,
                    max((fm_sub.horizontalAdvance(x) for x in l2), default=0.0),
                    len(l2) * fm_sub.height() * 1.15,
                ),
            ]

        bilingual_mode = str(style.get("bilingualMode") or "both").strip().lower()
        cur_a, cur_b = _filter_bilingual(raw_cur, bilingual_mode)
        nxt_a, nxt_b = _filter_bilingual(raw_nxt, bilingual_mode)

        def make_block(kind: str, text: str, px: float, bold: bool, color: QColor, ow_mul: float, w_lim: float) -> _Block | None:
            if not text:
                return None
            f = _make_font(fam, px, bold)
            fm = QFontMetricsF(f)
            lines = _wrap_text(text, fm, w_lim)
            if not lines:
                return None
            lh = fm.height() * 1.16
            bw = max(fm.horizontalAdvance(x) for x in lines)
            return _Block(
                kind, lines, f, fm, color, oc,
                outline_w * ow_mul, shadow * ow_mul,
                lh, bw, lh * len(lines),
            )

        horiz = next_pos in ("left", "right")
        cur_w = avail_w * 0.54 if (horiz and raw_cur and raw_nxt) else avail_w
        nxt_w = avail_w * 0.42 if (horiz and raw_cur and raw_nxt) else avail_w

        cur_blocks: list[_Block] = []
        if cur_a:
            b = make_block("main", cur_a, font_size, is_bold, fg, 1.0, cur_w)
            if b:
                cur_blocks.append(b)
        if cur_b:
            b = make_block("sub", cur_b, max(12.0, font_size * 0.68), False, nfg, 0.52, cur_w)
            if b:
                cur_blocks.append(b)

        nxt_blocks: list[_Block] = []
        if nxt_a:
            b = make_block("next", nxt_a, max(12.0, font_size * next_scale), False, nfg, 0.48, nxt_w)
            if b:
                nxt_blocks.append(b)
        if nxt_b:
            b = make_block("next_sub", nxt_b, max(11.0, font_size * next_scale * 0.85), False, nfg, 0.42, nxt_w)
            if b:
                nxt_blocks.append(b)

        if next_pos in ("top", "left"):
            return nxt_blocks + cur_blocks
        return cur_blocks + nxt_blocks

    @classmethod
    def measure_height(
        cls,
        cur_text: str,
        next_text: str,
        style: dict[str, Any],
        target_width: int,
        locked: bool = False,
        top_inset: float = 0.0,
    ) -> int:
        pad_x = 26.0
        pad_y = 14.0
        show_lock = bool(style.get("showLock", True))
        reserve_r = (cls.LOCK_W + cls.LOCK_MARGIN + 8.0) if show_lock else 0.0
        avail_w = max(120.0, float(target_width) - pad_x * 2.0 - reserve_r)
        gap = _as_float(style.get("lineGap"), 8.0, 0.0, 32.0)
        next_pos = str(style.get("nextPos") or "bottom").lower()
        show_accent = bool(style.get("showAccent", True))
        accent_h = 3.0 if show_accent else 0.0

        blocks = cls._build_blocks(cur_text, next_text, style, avail_w, locked)
        if not blocks:
            return _as_int(68 + top_inset, 92, 72, 600)

        if next_pos in ("left", "right"):
            cur_h = sum(b.block_h for b in blocks if b.kind in ("main", "sub", "placeholder"))
            nxt_h = sum(b.block_h for b in blocks if b.kind in ("next", "next_sub"))
            content_h = max(cur_h, nxt_h)
        else:
            content_h = sum(b.block_h for b in blocks) + gap * max(0, len(blocks) - 1) * 0.65

        h = content_h + pad_y * 2.0 + accent_h + 6.0 + max(0.0, float(top_inset))
        if show_lock:
            h = max(h, cls.LOCK_H + cls.LOCK_MARGIN * 2.0 + 18.0)
        return _as_int(h, 92, 72, 600)

    @classmethod
    def _draw_stroked_line(
        cls,
        painter: QPainter,
        x: float,
        baseline_y: float,
        text: str,
        block: _Block,
    ) -> None:
        path = QPainterPath()
        path.addText(QPointF(x, baseline_y), block.font, text)

        if block.shadow > 0.1:
            sp = QPainterPath()
            sp.addText(QPointF(x + block.shadow, baseline_y + block.shadow), block.font, text)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 175))
            painter.drawPath(sp)

        if block.outline_w > 0.05:
            pen = QPen(block.outline_color, block.outline_w * 2.0)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(block.color)
        painter.drawPath(path)

    @classmethod
    def paint(
        cls,
        painter: QPainter,
        rect: QRectF,
        cur_text: str,
        next_text: str,
        style: dict[str, Any],
        locked: bool = False,
        hover_lock: bool = False,
        peeking: bool = False,
        top_inset: float = 0.0,
        reveal_lock: bool = True,
    ) -> RenderResult:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = rect.width()
        h = rect.height()
        pad_x = 26.0
        pad_y = 14.0
        radius = _as_float(style.get("radius"), 14.0, 0.0, 32.0)
        bg_transparent = bool(style.get("bgTransparent", False))
        bg_alpha_pct = _as_float(style.get("bgAlpha"), 72.0, 0.0, 100.0)
        bg_color = _safe_color(style.get("bgColor"), "#090A0D")
        show_accent = bool(style.get("showAccent", True))
        accent_color = _safe_color(style.get("accentColor"), "#E85D2A")
        show_lock = bool(style.get("showLock", True))
        align = str(style.get("align") or "center").lower()
        next_pos = str(style.get("nextPos") or "bottom").lower()
        gap = _as_float(style.get("lineGap"), 8.0, 0.0, 32.0)

        bar_rect = rect.adjusted(1.0, 1.0, -1.0, -1.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(bar_rect, radius, radius)

        # Draw backdrop only when unlocked & not transparent
        draw_bg = (not locked) and (not bg_transparent) and bg_alpha_pct > 0.5
        if draw_bg:
            fill = QColor(bg_color)
            fill.setAlphaF(bg_alpha_pct / 100.0)
            painter.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
            painter.setBrush(fill)
            painter.drawPath(clip_path)

            if show_accent:
                painter.save()
                painter.setClipPath(clip_path)
                painter.fillRect(
                    QRectF(bar_rect.left(), bar_rect.top(), bar_rect.width(), 3.5),
                    accent_color,
                )
                painter.restore()
        elif locked and peeking:
            # Subtle dashed outline only while user hovers unlock button
            pen = QPen(QColor(232, 93, 42, 130), 1.2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(clip_path)

        # Text region
        reserve_r = (cls.LOCK_W + cls.LOCK_MARGIN + 8.0) if show_lock else 0.0
        text_left = bar_rect.left() + pad_x
        text_w = max(80.0, bar_rect.width() - pad_x * 2.0 - reserve_r)
        accent_h = 3.5 if (draw_bg and show_accent) else 0.0
        content_top = bar_rect.top() + accent_h + max(0.0, float(top_inset))

        blocks = cls._build_blocks(cur_text, next_text, style, text_w, locked)

        def _line_x(line_text: str, fm: QFontMetricsF, area_left: float, area_w: float) -> float:
            lw = fm.horizontalAdvance(line_text)
            if align in ("left", "左对齐"):
                return area_left
            if align in ("right", "右对齐"):
                return area_left + max(0.0, area_w - lw)
            return area_left + max(0.0, (area_w - lw) / 2.0)

        if blocks:
            if next_pos in ("left", "right"):
                cur_group = [b for b in blocks if b.kind in ("main", "sub", "placeholder")]
                nxt_group = [b for b in blocks if b.kind in ("next", "next_sub")]
                groups = [g for g in ([nxt_group, cur_group] if next_pos == "left" else [cur_group, nxt_group]) if g]
                col_gap = 18.0
                if len(groups) == 2:
                    if next_pos == "left":
                        widths = [text_w * 0.42 - col_gap / 2, text_w * 0.58 - col_gap / 2]
                    else:
                        widths = [text_w * 0.58 - col_gap / 2, text_w * 0.42 - col_gap / 2]
                else:
                    widths = [text_w]
                cursor_x = text_left
                for grp, gw in zip(groups, widths):
                    gh = sum(b.block_h for b in grp)
                    y = content_top + max(pad_y, (bar_rect.height() - accent_h - gh) / 2.0)
                    for b in grp:
                        for ln in b.lines:
                            x = _line_x(ln, b.fm, cursor_x, gw)
                            cls._draw_stroked_line(painter, x, y + b.fm.ascent(), ln, b)
                            y += b.line_h
                    cursor_x += gw + col_gap
            else:
                step_gap = gap * 0.65
                total_h = sum(b.block_h for b in blocks) + step_gap * max(0, len(blocks) - 1)
                y = content_top + max(pad_y * 0.7, (bar_rect.height() - accent_h - total_h) / 2.0)
                for idx, b in enumerate(blocks):
                    for ln in b.lines:
                        x = _line_x(ln, b.fm, text_left, text_w)
                        cls._draw_stroked_line(painter, x, y + b.fm.ascent(), ln, b)
                        y += b.line_h
                    if idx < len(blocks) - 1:
                        y += step_gap

        # Lock pill button (always compute lock_rect for hit-testing when show_lock is True,
        # but hide it completely while locked unless mouse enters the subtitle area)
        lock_rect = QRectF()
        if show_lock:
            bw = cls.LOCK_W + (16.0 if (locked and hover_lock) else 0.0)
            bh = cls.LOCK_H
            lx = bar_rect.right() - bw - cls.LOCK_MARGIN
            ly = bar_rect.top() + cls.LOCK_MARGIN + (accent_h if draw_bg else 0.0)
            lock_rect = QRectF(lx, ly, bw, bh)

            if (not locked) or reveal_lock:
                if locked:
                    pill_bg = QColor("#FACC15") if hover_lock else QColor("#E85D2A")
                    pill_bg.setAlpha(240 if hover_lock else 210)
                    pill_fg = QColor("#111318") if hover_lock else QColor("#FFFFFF")
                    pill_border = QColor("#FEF08A") if hover_lock else QColor(255, 255, 255, 65)
                    label = "点此解锁" if hover_lock else "已锁定"
                else:
                    pill_bg = QColor("#334155") if hover_lock else QColor(30, 35, 46, 195)
                    pill_fg = QColor("#FFFFFF")
                    pill_border = QColor("#E85D2A") if hover_lock else QColor(255, 255, 255, 55)
                    label = "锁定"

                btn_path = QPainterPath()
                btn_path.addRoundedRect(lock_rect, bh / 2.0, bh / 2.0)
                painter.setPen(QPen(pill_border, 1.0))
                painter.setBrush(pill_bg)
                painter.drawPath(btn_path)

                bf = _make_font("Microsoft YaHei UI", 12, True)
                painter.setFont(bf)
                painter.setPen(pill_fg)
                painter.drawText(lock_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.restore()
        return RenderResult(width=int(w), height=int(h), lock_btn_rect=lock_rect)
