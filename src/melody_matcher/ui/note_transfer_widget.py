"""Interactive Melodic Note-Transfer Animation & Aligned Pitch Contour Visualizer.

Implements the signature album-to-album note-transfer animation:
  1. Departure (0% -> 25%): Extracted query melody notes lift out of the Query Song's
     album card on the left with glowing motion trails.
  2. Flight & Morph (25% -> 85%): Notes glide across the piano-roll stage while
     shifting vertically by `-key_offset_semitones` and scaling horizontally by
     `tempo_ratio`.
  3. Lock-On Snap (85% -> 100%): Query notes land directly onto the matching notes
     of the resembling target song with an emerald lock-in halo.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from melody_matcher.alignment.scorer import (
    describe_key_offset,
    describe_tempo_ratio,
    format_timestamp,
)
from melody_matcher.extraction.postprocess import segment_contour_to_notes
from melody_matcher.models import MatchResult, NoteEvent
from melody_matcher.ui.theme import PALETTE

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _midi_to_label(midi_val: float) -> str:
    m = round(midi_val)
    return f"{_NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1 = 1.4
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


class NoteTransferCanvas(QWidget):
    """60 FPS QPainter canvas animating notes from Query Album -> Matched Song's piano roll."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(300)

        self._query_title = "Query Song"
        self._match: MatchResult | None = None
        self._query_notes: list[NoteEvent] = []
        self._target_notes: list[NoteEvent] = []

        # Relative timing & pitch bounds for the stage
        self._q_origin = 0.0
        self._q_span = 1.0
        self._m_origin = 0.0
        self._m_span = 1.0
        self._pitch_min = 48.0
        self._pitch_max = 76.0

        self._progress = 0.0  # 0.0 .. 1.0
        self._playing = False
        self._loop = False

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 FPS
        self._timer.timeout.connect(self._on_tick)
        self._progress_callback = None

    def set_progress_listener(self, callback) -> None:
        self._progress_callback = callback

    @property
    def progress(self) -> float:
        return self._progress

    def set_progress(self, value: float) -> None:
        self._progress = max(0.0, min(1.0, float(value)))
        if self._progress_callback is not None:
            self._progress_callback(self._progress)
        self.update()

    def set_loop(self, enabled: bool) -> None:
        self._loop = bool(enabled)

    def set_match(self, query_title: str, match: MatchResult | None) -> None:
        """Load a new MatchResult, extract display notes, and start the transfer animation."""
        self._timer.stop()
        self._playing = False
        self._query_title = query_title or "Query Song"
        self._match = match
        self._query_notes = []
        self._target_notes = []

        if match is None:
            self.set_progress(0.0)
            return

        # Segment clean note pills from the aligned pitch contours (fallback to sampled points)
        if (
            match.aligned_query_times is not None
            and match.aligned_query_pitch is not None
            and len(match.aligned_query_times) > 2
        ):
            q_voic = np.where(np.isfinite(match.aligned_query_pitch), 1.0, 0.0).astype(np.float32)
            self._query_notes = segment_contour_to_notes(
                match.aligned_query_times,
                match.aligned_query_pitch,
                q_voic,
            )

        if (
            match.aligned_match_times is not None
            and match.aligned_match_pitch is not None
            and len(match.aligned_match_times) > 2
        ):
            m_voic = np.where(np.isfinite(match.aligned_match_pitch), 1.0, 0.0).astype(np.float32)
            self._target_notes = segment_contour_to_notes(
                match.aligned_match_times,
                match.aligned_match_pitch,
                m_voic,
            )

        # Keep animation readable (cap to at most 48 most prominent notes if very busy)
        if len(self._query_notes) > 48:
            self._query_notes = sorted(
                sorted(self._query_notes, key=lambda n: n.duration, reverse=True)[:48],
                key=lambda n: n.onset,
            )
        if len(self._target_notes) > 48:
            self._target_notes = sorted(
                sorted(self._target_notes, key=lambda n: n.duration, reverse=True)[:48],
                key=lambda n: n.onset,
            )

        self._q_origin = match.query_start_sec
        self._q_span = max(0.5, match.query_end_sec - match.query_start_sec)
        self._m_origin = match.match_start_sec
        self._m_span = max(0.5, match.match_end_sec - match.match_start_sec)

        # Compute comfortable shared pitch window covering both original and transposed notes
        all_pitches: list[float] = []
        key_off = match.key_offset_semitones
        for n in self._query_notes:
            all_pitches.append(n.pitch_midi)
            all_pitches.append(n.pitch_midi - key_off)
        for n in self._target_notes:
            all_pitches.append(n.pitch_midi)

        if all_pitches:
            p_lo = float(np.percentile(all_pitches, 5))
            p_hi = float(np.percentile(all_pitches, 95))
            if p_hi - p_lo < 12.0:
                mid = 0.5 * (p_lo + p_hi)
                p_lo, p_hi = mid - 6.0, mid + 6.0
            self._pitch_min = math.floor(p_lo) - 2.0
            self._pitch_max = math.ceil(p_hi) + 2.0
        else:
            self._pitch_min, self._pitch_max = 48.0, 76.0

        self.replay()

    def replay(self) -> None:
        if self._match is None:
            return
        self.set_progress(0.0)
        self._playing = True
        self._timer.start()

    def pause(self) -> None:
        self._playing = False
        self._timer.stop()

    def _on_tick(self) -> None:
        if not self._playing:
            return
        # Full transfer takes ~2.8 seconds (smooth cinematic glide)
        next_p = self._progress + (16.0 / 2800.0)
        if next_p >= 1.0:
            if self._loop:
                self.set_progress(0.0)
            else:
                self.set_progress(1.0)
                self._playing = False
                self._timer.stop()
        else:
            self.set_progress(next_p)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, _event: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        p.fillRect(QRectF(0, 0, w, h), QColor(PALETTE["bg_surface"]))

        if self._match is None:
            p.setPen(QColor(PALETTE["text_muted"]))
            p.setFont(QFont("SF Pro Text", 13))
            p.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignmentFlag.AlignCenter,
                "Load a song & run a search, then select any match to watch the\n"
                "melody notes transfer from the query album onto the matched song.",
            )
            p.end()
            return

        # Layout: Left Album Card | Center Piano-Roll Stage | Right Album Card
        margin = 14.0
        card_w = min(148.0, max(110.0, w * 0.17))
        card_h = min(215.0, h - 2.0 * margin - 34.0)
        card_y = (h - card_h) * 0.5 + 8.0

        left_card = QRectF(margin, card_y, card_w, card_h)
        right_card = QRectF(w - margin - card_w, card_y, card_w, card_h)
        stage = QRectF(
            left_card.right() + 16.0,
            margin + 28.0,
            max(120.0, right_card.left() - left_card.right() - 32.0),
            max(120.0, h - 2.0 * margin - 42.0),
        )

        # Draw top HUD banner with live morph phase
        self._draw_hud(p, QRectF(margin, 6.0, w - 2 * margin, 24.0))

        # Draw center piano-roll stage background & horizontal pitch gridlines
        self._draw_stage_grid(p, stage)

        # Draw Left & Right stylized album cards
        self._draw_album_card(
            p,
            left_card,
            title=self._query_title,
            subtitle=(
                f"{format_timestamp(self._match.query_start_sec)}–"
                f"{format_timestamp(self._match.query_end_sec)}"
            ),
            accent=QColor(PALETTE["accent_query"]),
            glow_intensity=max(0.0, 1.0 - self._progress * 1.6),
        )
        snap_glow = max(0.0, (self._progress - 0.72) / 0.28)
        self._draw_album_card(
            p,
            right_card,
            title=self._match.title,
            subtitle=(
                f"{format_timestamp(self._match.match_start_sec)}–"
                f"{format_timestamp(self._match.match_end_sec)}"
            ),
            accent=QColor(PALETTE["accent_match"]),
            glow_intensity=snap_glow,
        )

        # Draw target song's fixed melody notes on the piano-roll stage
        self._draw_target_notes(p, stage, snap_glow=snap_glow)

        # Draw animated query notes flying out of Left Album -> morphing -> snapping onto Target!
        self._draw_flying_query_notes(p, left_card, stage)

        p.end()

    def _draw_hud(self, p: QPainter, rect: QRectF) -> None:
        assert self._match is not None
        t = self._progress
        if t < 0.25:
            phase = "1 / 3  Extracting melody notes from Query Album..."
            badge_col = QColor(PALETTE["accent_query"])
        elif t < 0.85:
            phase = (
                f"2 / 3  Aligning  ·  {describe_key_offset(self._match.key_offset_semitones)}"
                f"  ·  {describe_tempo_ratio(self._match.tempo_ratio)}"
            )
            badge_col = QColor(PALETTE["accent_primary_hover"])
        else:
            phase = (
                f"3 / 3  Matched!  ·  {self._match.similarity_score * 100:.1f}% similarity  ·  "
                f"Notes locked onto {self._match.title}"
            )
            badge_col = QColor(PALETTE["accent_snap"])

        p.setFont(QFont("SF Pro Text", 11, QFont.Weight.DemiBold))
        p.setPen(badge_col)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, phase)

    def _draw_stage_grid(self, p: QPainter, stage: QRectF) -> None:
        # Rounded stage container
        bg_path = QPainterPath()
        bg_path.addRoundedRect(stage, 10.0, 10.0)
        p.fillPath(bg_path, QColor("#111622"))
        p.setPen(QPen(QColor(PALETTE["border"]), 1.0))
        p.drawPath(bg_path)

        # Subtle pitch gridlines every 4 semitones
        p.setFont(QFont("SF Pro Text", 9))
        p_lo = int(self._pitch_min)
        p_hi = int(self._pitch_max)
        step = 4 if (p_hi - p_lo) <= 28 else 6
        for midi_p in range(p_lo - (p_lo % step) + step, p_hi, step):
            y = self._pitch_to_y(float(midi_p), stage)
            p.setPen(QPen(QColor(44, 53, 72, 110), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(stage.left() + 34.0, y), QPointF(stage.right() - 8.0, y))
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(
                QRectF(stage.left() + 4.0, y - 7.0, 28.0, 14.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                _midi_to_label(midi_p),
            )

        # Legend in top-right corner of stage (spaced cleanly without overlap)
        items = [
            (PALETTE["accent_query"], "Query Notes"),
            (PALETTE["accent_match"], "Target Song"),
            (PALETTE["accent_snap"], "Aligned Lock"),
        ]
        p.setFont(QFont("SF Pro Text", 9))
        fm = p.fontMetrics()
        total_w = sum(fm.horizontalAdvance(lbl) + 22.0 for _, lbl in items)
        ox = max(stage.left() + 40.0, stage.right() - total_w - 8.0)
        ly = stage.top() + 8.0
        for col, label in items:
            p.setBrush(QColor(col))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(ox + 4.0, ly + 5.0), 3.5, 3.5)
            p.setPen(QColor(PALETTE["text_secondary"]))
            p.drawText(QPointF(ox + 11.0, ly + 8.5), label)
            ox += fm.horizontalAdvance(label) + 22.0
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_album_card(
        self,
        p: QPainter,
        rect: QRectF,
        *,
        title: str,
        subtitle: str,
        accent: QColor,
        glow_intensity: float,
    ) -> None:
        # Outer card glow when active
        if glow_intensity > 0.02:
            glow_col = QColor(accent)
            glow_col.setAlpha(int(65 * glow_intensity))
            p.setPen(QPen(glow_col, 6.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-2, -2, 2, 2), 12.0, 12.0)

        card_path = QPainterPath()
        card_path.addRoundedRect(rect, 10.0, 10.0)
        p.fillPath(card_path, QColor(PALETTE["bg_elevated"]))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(accent if glow_intensity > 0.1 else QColor(PALETTE["border"]), 1.4))
        p.drawPath(card_path)

        # Stylized vinyl / album artwork square at top of card
        art_margin = 12.0
        art_size = min(rect.width() - 2 * art_margin, rect.height() * 0.56)
        art_rect = QRectF(
            rect.center().x() - art_size * 0.5,
            rect.top() + art_margin,
            art_size,
            art_size,
        )
        grad = QLinearGradient(art_rect.topLeft(), art_rect.bottomRight())
        grad.setColorAt(0.0, accent.darker(155))
        grad.setColorAt(1.0, QColor("#0F1219"))
        p.setBrush(QBrush(grad))
        p.setPen(QPen(accent, 1.0))
        p.drawRoundedRect(art_rect, 8.0, 8.0)

        # Vinyl disc grooves inside album art
        center = art_rect.center()
        r_outer = art_size * 0.36
        p.setBrush(QColor("#0B0E14"))
        p.setPen(QPen(QColor(255, 255, 255, 35), 1.0))
        p.drawEllipse(center, r_outer, r_outer)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(center, r_outer * 0.68, r_outer * 0.68)
        p.setBrush(accent)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(center, r_outer * 0.28, r_outer * 0.28)
        p.setBrush(QColor("#0F1219"))
        p.drawEllipse(center, r_outer * 0.09, r_outer * 0.09)

        # Title & timestamp badge (clean up underscore filenames so word-wrap works nicely)
        display_title = title.replace("_", " ").title() if "_" in title else title
        text_rect = QRectF(
            rect.left() + 8.0,
            art_rect.bottom() + 6.0,
            rect.width() - 16.0,
            38.0,
        )
        p.setPen(QColor(PALETTE["text_primary"]))
        p.setFont(QFont("SF Pro Text", 9.5, QFont.Weight.DemiBold))
        elided = p.fontMetrics().elidedText(
            display_title, Qt.TextElideMode.ElideRight, int(text_rect.width() * 2.1)
        )
        p.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            elided,
        )

        sub_rect = QRectF(rect.left() + 4.0, rect.bottom() - 22.0, rect.width() - 8.0, 18.0)
        p.setPen(accent)
        p.setFont(QFont("SF Pro Text", 8.5))
        p.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, subtitle)

    def _draw_target_notes(self, p: QPainter, stage: QRectF, *, snap_glow: float) -> None:
        inner = stage.adjusted(38.0, 26.0, -12.0, -14.0)
        amber = QColor(PALETTE["accent_match"])
        snap_col = QColor(PALETTE["accent_snap"])

        for note in self._target_notes:
            u0 = (note.onset - self._m_origin) / self._m_span
            u1 = (note.offset - self._m_origin) / self._m_span
            x0 = inner.left() + np.clip(u0, 0.0, 1.0) * inner.width()
            x1 = inner.left() + np.clip(u1, 0.0, 1.0) * inner.width()
            nw = max(7.0, x1 - x0)
            y = self._pitch_to_y(note.pitch_midi, stage)
            pill = QRectF(x0, y - 5.5, nw, 11.0)

            # Soft glow pulse when query notes lock in
            if snap_glow > 0.05:
                halo = QColor(snap_col)
                halo.setAlpha(int(95 * snap_glow))
                p.setBrush(halo)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(pill.adjusted(-3, -3, 3, 3), 7.0, 7.0)

            fill = QColor(amber)
            fill.setAlpha(155)
            p.setBrush(fill)
            p.setPen(QPen(amber.lighter(125), 1.0))
            p.drawRoundedRect(pill, 5.0, 5.0)

    def _draw_flying_query_notes(
        self,
        p: QPainter,
        left_card: QRectF,
        stage: QRectF,
    ) -> None:
        assert self._match is not None
        if not self._query_notes:
            return

        inner = stage.adjusted(38.0, 26.0, -12.0, -14.0)
        album_origin = QPointF(left_card.center().x(), left_card.top() + left_card.height() * 0.35)
        key_off = self._match.key_offset_semitones
        cyan = QColor(PALETTE["accent_query"])
        emerald = QColor(PALETTE["accent_snap"])

        n_total = max(1, len(self._query_notes))

        for idx, note in enumerate(self._query_notes):
            # Subtle wave stagger so notes peel off the album cover sequentially like ribbons
            stagger = 0.14 * (idx / n_total)
            local_t = max(0.0, min(1.0, (self._progress - stagger * 0.5) / max(0.2, 1.0 - stagger * 0.5)))

            # Original query note coordinates (before key transposition & tempo alignment)
            q_u0 = (note.onset - self._q_origin) / self._q_span
            q_u1 = (note.offset - self._q_origin) / self._q_span
            # Start slightly compressed on the left half of stage if query tempo != match tempo
            orig_x0 = inner.left() + np.clip(q_u0, 0.0, 1.0) * inner.width() * 0.88
            orig_x1 = inner.left() + np.clip(q_u1, 0.0, 1.0) * inner.width() * 0.88
            orig_w = max(7.0, orig_x1 - orig_x0)
            orig_y = self._pitch_to_y(note.pitch_midi, stage)

            # Destination coordinates (transposed by -key_offset and aligned to target span!)
            dst_x0 = inner.left() + np.clip(q_u0, 0.0, 1.0) * inner.width()
            dst_x1 = inner.left() + np.clip(q_u1, 0.0, 1.0) * inner.width()
            dst_w = max(7.0, dst_x1 - dst_x0)
            dst_y = self._pitch_to_y(note.pitch_midi - key_off, stage)

            if local_t < 0.30:
                # Phase 1: Notes launch out of the Query Song's album cover
                u = _ease_out_back(local_t / 0.30)
                cx = album_origin.x() + (orig_x0 - album_origin.x()) * u
                cy = album_origin.y() + (orig_y - album_origin.y()) * u
                nw = 4.0 + (orig_w - 4.0) * min(1.0, u)
                nh = 4.0 + 6.0 * min(1.0, u)
                alpha = int(min(255, 70 + 185 * min(1.0, local_t / 0.15)))
                trail_start = album_origin
                color = QColor(cyan)
            else:
                # Phase 2 & 3: Glide, transpose vertically, stretch horizontally, and snap!
                u = _ease_in_out_cubic((local_t - 0.30) / 0.70)
                # Gentle parabolic arc during mid-flight so the transfer feels organic
                arc = -14.0 * math.sin(math.pi * u)
                cx = orig_x0 + (dst_x0 - orig_x0) * u
                cy = orig_y + (dst_y - orig_y) * u + arc
                nw = orig_w + (dst_w - orig_w) * u
                nh = 10.0
                alpha = 235
                trail_start = QPointF(orig_x0 + orig_w * 0.5, orig_y)

                # Blend cyan -> emerald as note snaps into alignment at u -> 1.0
                snap_blend = max(0.0, (u - 0.75) / 0.25)
                color = QColor(
                    round(cyan.red() + (emerald.red() - cyan.red()) * snap_blend),
                    round(cyan.green() + (emerald.green() - cyan.green()) * snap_blend),
                    round(cyan.blue() + (emerald.blue() - cyan.blue()) * snap_blend),
                )

            # Faint glowing motion trail while in flight (fades out once locked)
            if 0.04 < local_t < 0.94:
                trail_alpha = int(55 * math.sin(math.pi * local_t))
                trail_col = QColor(cyan)
                trail_col.setAlpha(trail_alpha)
                p.setPen(QPen(trail_col, 1.4))
                p.drawLine(trail_start, QPointF(cx + nw * 0.5, cy))

            # Draw the glowing note pill
            pill = QRectF(cx, cy - nh * 0.5, nw, nh)
            grad = QRadialGradient(pill.center(), max(nw, 14.0) * 0.8)
            glow = QColor(color)
            glow.setAlpha(int(alpha * 0.38))
            grad.setColorAt(0.0, glow)
            grad.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))
            p.setBrush(QBrush(grad))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(pill.adjusted(-4, -4, 4, 4), 8.0, 8.0)

            fill = QColor(color)
            fill.setAlpha(alpha)
            p.setBrush(fill)
            p.setPen(QPen(color.lighter(135), 1.1))
            p.drawRoundedRect(pill, 4.5, 4.5)

    def _pitch_to_y(self, pitch_midi: float, stage: QRectF) -> float:
        inner_top = stage.top() + 26.0
        inner_bot = stage.bottom() - 14.0
        span = max(1.0, self._pitch_max - self._pitch_min)
        norm = (pitch_midi - self._pitch_min) / span
        norm = max(0.0, min(1.0, norm))
        return inner_bot - norm * (inner_bot - inner_top)


class MatchVisualizerWidget(QWidget):
    """Tabbed match visualizer combining the Note-Transfer Animation and Pitch-Contour Overlay."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating_slider = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._tabs = QTabWidget()

        # Tab 1: Melodic Note-Transfer Animation
        anim_tab = QWidget()
        anim_layout = QVBoxLayout(anim_tab)
        anim_layout.setContentsMargins(8, 8, 8, 8)
        anim_layout.setSpacing(6)

        self.canvas = NoteTransferCanvas()
        self.canvas.set_progress_listener(self._on_canvas_progress)
        anim_layout.addWidget(self.canvas, stretch=1)

        ctrl_row = QHBoxLayout()
        self.btn_replay = QPushButton("▶ Replay Transfer")
        self.btn_replay.clicked.connect(self.canvas.replay)
        self.btn_loop = QPushButton("↻ Loop: Off")
        self.btn_loop.setCheckable(True)
        self.btn_loop.toggled.connect(self._on_loop_toggled)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._on_slider_moved)

        self.lbl_pct = QLabel("0%")
        self.lbl_pct.setObjectName("MutedLabel")
        self.lbl_pct.setFixedWidth(36)

        ctrl_row.addWidget(self.btn_replay)
        ctrl_row.addWidget(self.btn_loop)
        ctrl_row.addWidget(QLabel("Morph:"))
        ctrl_row.addWidget(self.slider, stretch=1)
        ctrl_row.addWidget(self.lbl_pct)
        anim_layout.addLayout(ctrl_row)

        self._tabs.addTab(anim_tab, "✨ Note-Transfer Animation")

        # Tab 2: Aligned Pitch-Contour Overlay (pyqtgraph)
        contour_tab = QWidget()
        contour_layout = QVBoxLayout(contour_tab)
        contour_layout.setContentsMargins(8, 8, 8, 8)

        self._contour_plot = pg.PlotWidget()
        self._contour_plot.setBackground(PALETTE["bg_surface"])
        self._contour_plot.showGrid(x=True, y=True, alpha=0.18)
        self._contour_plot.addLegend(offset=(10, 10))
        self._contour_plot.setLabel("bottom", "Normalized Match Progress (%)", color=PALETTE["text_secondary"])
        self._contour_plot.setLabel("left", "Pitch (MIDI semitones)", color=PALETTE["text_secondary"])
        self._query_curve = self._contour_plot.plot(
            pen=pg.mkPen(PALETTE["accent_query"], width=2.2),
            name="Query (transposed to match key)",
        )
        self._match_curve = self._contour_plot.plot(
            pen=pg.mkPen(PALETTE["accent_match"], width=2.0, style=Qt.PenStyle.DashLine),
            name="Matched Song",
        )
        contour_layout.addWidget(self._contour_plot)
        self._tabs.addTab(contour_tab, "📈 Aligned Pitch Contour")

        layout.addWidget(self._tabs, stretch=1)

        self.lbl_explanation = QLabel("Select a matched song from the table to inspect alignment details.")
        self.lbl_explanation.setObjectName("MutedLabel")
        self.lbl_explanation.setWordWrap(True)
        layout.addWidget(self.lbl_explanation)

    def show_match(self, query_title: str, match: MatchResult | None) -> None:
        self.canvas.set_match(query_title, match)
        if match is None:
            self._query_curve.setData([], [])
            self._match_curve.setData([], [])
            self.lbl_explanation.setText("No match selected.")
            return

        self.lbl_explanation.setText(match.explanation)

        if (
            match.aligned_query_pitch is not None
            and match.aligned_match_pitch is not None
            and len(match.aligned_query_pitch) > 1
            and len(match.aligned_match_pitch) > 1
        ):
            qx = np.linspace(0.0, 100.0, len(match.aligned_query_pitch))
            mx = np.linspace(0.0, 100.0, len(match.aligned_match_pitch))
            # Shift query into matched song's key so visual overlap is immediately obvious
            q_transposed = match.aligned_query_pitch - np.float32(match.key_offset_semitones)
            self._query_curve.setData(qx, q_transposed)
            self._match_curve.setData(mx, match.aligned_match_pitch)
        else:
            self._query_curve.setData([], [])
            self._match_curve.setData([], [])

    def _on_loop_toggled(self, checked: bool) -> None:
        self.btn_loop.setText("↻ Loop: On" if checked else "↻ Loop: Off")
        self.canvas.set_loop(checked)
        if checked and self.canvas.progress >= 1.0:
            self.canvas.replay()

    def _on_slider_moved(self, val: int) -> None:
        if self._updating_slider:
            return
        self.canvas.pause()
        self.canvas.set_progress(val / 1000.0)

    def _on_canvas_progress(self, progress: float) -> None:
        self._updating_slider = True
        try:
            self.slider.setValue(round(progress * 1000))
            self.lbl_pct.setText(f"{round(progress * 100)}%")
        finally:
            self._updating_slider = False
