"""Interactive Melodic Note-Transfer Animation & A/B Pattern Comparison Visualizer.

Features:
  - 60 FPS album-to-album Note-Transfer Animation (Departure -> Transpose/Warp -> Lock-On).
  - Click directly on the left album card, right album card, or any note/position on the
    piano-roll stage to immediately hear that exact pattern or jump to that note.
  - DAW-style A/B switcher (`A: Query`, `B: Matched`, `A -> B Alternate`, `Stop`) with
    live sweeping playhead and real-time note illumination across both tabs.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QLinearGradient,
    QMouseEvent,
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
    """Interactive 60 FPS QPainter canvas with clickable album cards, notes, and live playhead."""

    # Emitted when user clicks the left album, right album, or piano-roll stage:
    # (lane: "query" | "match", start_fraction: 0.0 .. 1.0)
    play_requested = Signal(str, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(300)
        self.setMouseTracking(True)

        self._query_title = "Query Song"
        self._match: MatchResult | None = None
        self._query_notes: list[NoteEvent] = []
        self._target_notes: list[NoteEvent] = []

        self._q_origin = 0.0
        self._q_span = 1.0
        self._m_origin = 0.0
        self._m_span = 1.0
        self._pitch_min = 48.0
        self._pitch_max = 76.0

        self._progress = 0.0  # morph animation 0.0 .. 1.0
        self._playing = False
        self._loop = False

        # Live A/B audio listening state
        self._active_lane: str | None = None  # "query" | "match" | None
        self._audio_playhead: float | None = None  # 0.0 .. 1.0 across matched pattern

        # Cached interactive hitboxes updated during layout/paint
        self._left_card = QRectF()
        self._right_card = QRectF()
        self._stage = QRectF()
        self._stage_inner = QRectF()
        self._query_hitboxes: list[tuple[QRectF, NoteEvent, float]] = []
        self._target_hitboxes: list[tuple[QRectF, NoteEvent, float]] = []
        self._hover_target: tuple[str, int] | None = None  # ("query"|"match"|"card", idx)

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

    def set_audio_state(self, active_lane: str | None, playhead_frac: float | None) -> None:
        """Update which song lane ('query' | 'match' | None) is playing and the playhead [0..1]."""
        self._active_lane = active_lane
        self._audio_playhead = (
            max(0.0, min(1.0, float(playhead_frac))) if playhead_frac is not None else None
        )
        self.update()

    def set_match(self, query_title: str, match: MatchResult | None) -> None:
        """Load a new MatchResult, extract display notes, and start the transfer animation."""
        self._timer.stop()
        self._playing = False
        self._query_title = query_title or "Query Song"
        self._match = match
        self._query_notes = []
        self._target_notes = []
        self._active_lane = None
        self._audio_playhead = None
        self._hover_target = None

        if match is None:
            self.set_progress(0.0)
            return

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
    # Mouse Interaction (Click-to-Listen & Hover Tooltips)
    # ------------------------------------------------------------------

    def _hit_test(self, pos: QPointF) -> tuple[str, float, str | None, tuple[str, int] | None]:
        """Resolve a mouse coordinate to `(lane, start_fraction, tooltip, hover_key)`."""
        if self._match is None:
            return "", 0.0, None, None

        if self._left_card.contains(pos):
            return "query", 0.0, "Click to play Query Song pattern (A)", ("card", 0)
        if self._right_card.contains(pos):
            return "match", 0.0, "Click to play Matched Song pattern (B)", ("card", 1)

        # Prioritize notes belonging to the currently active lane when overlapping
        check_order = (
            [("match", self._target_hitboxes), ("query", self._query_hitboxes)]
            if self._active_lane == "match"
            else [("query", self._query_hitboxes), ("match", self._target_hitboxes)]
        )
        for lane, boxes in check_order:
            for idx, (rect, note, frac) in enumerate(boxes):
                if rect.adjusted(-3, -4, 3, 4).contains(pos):
                    song_label = "Query (A)" if lane == "query" else "Matched Song (B)"
                    tip = (
                        f"{song_label} · {_midi_to_label(note.pitch_midi)} at "
                        f"{format_timestamp(note.onset)} — Click to play from here"
                    )
                    return lane, frac, tip, (lane, idx)

        # Clicking empty space inside the piano-roll stage seeks the active lane (default: match)
        if self._stage_inner.contains(pos) and self._stage_inner.width() > 1.0:
            frac = float(
                np.clip((pos.x() - self._stage_inner.left()) / self._stage_inner.width(), 0.0, 0.95)
            )
            lane = self._active_lane or "match"
            song_label = "Query (A)" if lane == "query" else "Matched Song (B)"
            return lane, frac, f"Click to play {song_label} from {round(frac * 100)}%", None

        return "", 0.0, None, None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        lane, _frac, tip, hover_key = self._hit_test(event.position())
        if lane:
            self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            if tip:
                self.setToolTip(tip)
        else:
            self.unsetCursor()
            self.setToolTip("")

        if hover_key != self._hover_target:
            self._hover_target = hover_key
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            lane, frac, _tip, _hover_key = self._hit_test(event.position())
            if lane:
                self.play_requested.emit(lane, frac)
                return
        super().mousePressEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _compute_layout(self) -> tuple[QRectF, QRectF, QRectF, QRectF]:
        w = float(self.width())
        h = float(self.height())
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
        inner = stage.adjusted(38.0, 26.0, -12.0, -14.0)
        return left_card, right_card, stage, inner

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
                "melody notes transfer — and click any note or album to listen!",
            )
            p.end()
            return

        left_card, right_card, stage, inner = self._compute_layout()
        self._left_card = left_card
        self._right_card = right_card
        self._stage = stage
        self._stage_inner = inner

        self._draw_hud(p, QRectF(14.0, 6.0, w - 28.0, 24.0))
        self._draw_stage_grid(p, stage)

        query_glow = (
            1.0
            if self._active_lane == "query"
            else max(0.0, 1.0 - self._progress * 1.6)
        )
        snap_glow = max(0.0, (self._progress - 0.72) / 0.28)
        match_glow = 1.0 if self._active_lane == "match" else snap_glow

        self._draw_album_card(
            p,
            left_card,
            title=self._query_title,
            subtitle=(
                f"{format_timestamp(self._match.query_start_sec)}–"
                f"{format_timestamp(self._match.query_end_sec)}"
            ),
            badge="▶ PLAYING A" if self._active_lane == "query" else "CLICK TO PLAY A",
            accent=QColor(PALETTE["accent_query"]),
            glow_intensity=query_glow,
            hovered=(self._hover_target == ("card", 0)),
        )
        self._draw_album_card(
            p,
            right_card,
            title=self._match.title,
            subtitle=(
                f"{format_timestamp(self._match.match_start_sec)}–"
                f"{format_timestamp(self._match.match_end_sec)}"
            ),
            badge="▶ PLAYING B" if self._active_lane == "match" else "CLICK TO PLAY B",
            accent=QColor(PALETTE["accent_match"]),
            glow_intensity=match_glow,
            hovered=(self._hover_target == ("card", 1)),
        )

        self._draw_target_notes(p, stage, inner, snap_glow=snap_glow)
        self._draw_flying_query_notes(p, left_card, stage, inner)
        self._draw_audio_playhead(p, stage, inner)

        p.end()

    def _draw_hud(self, p: QPainter, rect: QRectF) -> None:
        assert self._match is not None
        q_name = (
            self._query_title.replace("_", " ").title()
            if "_" in self._query_title
            else self._query_title
        )
        if self._active_lane == "query":
            phase = f"▶ Playing A ({q_name})  ·  Click B or any amber note to switch live"
            badge_col = QColor(PALETTE["accent_query"])
        elif self._active_lane == "match":
            phase = f"▶ Playing B ({self._match.title})  ·  Click A or any cyan note to switch live"
            badge_col = QColor(PALETTE["accent_match"])
        else:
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
                    f"3 / 3  Matched ({self._match.similarity_score * 100:.1f}%)  ·  "
                    "Click any note or album to listen & compare A / B"
                )
                badge_col = QColor(PALETTE["accent_snap"])

        p.setFont(QFont("SF Pro Text", 10.5, QFont.Weight.DemiBold))
        elided = p.fontMetrics().elidedText(
            phase, Qt.TextElideMode.ElideRight, int(rect.width() - 8.0)
        )
        p.setPen(badge_col)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, elided)

    def _draw_stage_grid(self, p: QPainter, stage: QRectF) -> None:
        bg_path = QPainterPath()
        bg_path.addRoundedRect(stage, 10.0, 10.0)
        p.fillPath(bg_path, QColor("#111622"))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(PALETTE["border"]), 1.0))
        p.drawPath(bg_path)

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

        items = [
            (PALETTE["accent_query"], "A: Query Notes"),
            (PALETTE["accent_match"], "B: Target Song"),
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
        badge: str,
        accent: QColor,
        glow_intensity: float,
        hovered: bool,
    ) -> None:
        eff_glow = max(glow_intensity, 0.55 if hovered else 0.0)
        if eff_glow > 0.02:
            glow_col = QColor(accent)
            glow_col.setAlpha(int(75 * eff_glow))
            p.setPen(QPen(glow_col, 6.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-2, -2, 2, 2), 12.0, 12.0)

        card_path = QPainterPath()
        card_path.addRoundedRect(rect, 10.0, 10.0)
        p.fillPath(card_path, QColor("#242C3D" if hovered else PALETTE["bg_elevated"]))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(accent if eff_glow > 0.1 else QColor(PALETTE["border"]), 1.5))
        p.drawPath(card_path)

        art_margin = 12.0
        art_size = min(rect.width() - 2 * art_margin, rect.height() * 0.48)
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

        display_title = title.replace("_", " ").title() if "_" in title else title
        text_rect = QRectF(
            rect.left() + 8.0,
            art_rect.bottom() + 6.0,
            rect.width() - 16.0,
            36.0,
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

        sub_rect = QRectF(rect.left() + 4.0, rect.bottom() - 36.0, rect.width() - 8.0, 16.0)
        p.setPen(accent)
        p.setFont(QFont("SF Pro Text", 8.5))
        p.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, subtitle)

        badge_rect = QRectF(rect.left() + 8.0, rect.bottom() - 20.0, rect.width() - 16.0, 15.0)
        p.setPen(QColor("#FFFFFF" if eff_glow > 0.7 else PALETTE["text_secondary"]))
        p.setFont(QFont("SF Pro Text", 7.8, QFont.Weight.Bold))
        p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_target_notes(
        self,
        p: QPainter,
        stage: QRectF,
        inner: QRectF,
        *,
        snap_glow: float,
    ) -> None:
        self._target_hitboxes = []
        amber = QColor(PALETTE["accent_match"])
        snap_col = QColor(PALETTE["accent_snap"])

        # Dim slightly if user is solo-auditioning A (Query), brighten if listening to B (Match)
        lane_dim = 0.40 if self._active_lane == "query" else 1.0
        ph = self._audio_playhead

        for idx, note in enumerate(self._target_notes):
            u0 = float(np.clip((note.onset - self._m_origin) / self._m_span, 0.0, 1.0))
            u1 = float(np.clip((note.offset - self._m_origin) / self._m_span, 0.0, 1.0))
            x0 = inner.left() + u0 * inner.width()
            x1 = inner.left() + u1 * inner.width()
            nw = max(7.0, x1 - x0)
            y = self._pitch_to_y(note.pitch_midi, stage)
            pill = QRectF(x0, y - 5.5, nw, 11.0)
            self._target_hitboxes.append((pill, note, u0))

            is_playing_note = self._active_lane == "match" and ph is not None and (u0 - 0.015 <= ph <= u1 + 0.015)
            is_hovered = self._hover_target == ("match", idx)

            if is_playing_note or is_hovered:
                halo = QColor("#FDE68A" if is_playing_note else amber)
                halo.setAlpha(170 if is_playing_note else 110)
                p.setBrush(halo)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(pill.adjusted(-4, -4, 4, 4), 8.0, 8.0)
            elif snap_glow > 0.05 and self._active_lane is None:
                halo = QColor(snap_col)
                halo.setAlpha(int(95 * snap_glow))
                p.setBrush(halo)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(pill.adjusted(-3, -3, 3, 3), 7.0, 7.0)

            fill = QColor(amber.lighter(135) if is_playing_note else amber)
            fill.setAlpha(int((245 if is_playing_note else 175) * lane_dim))
            p.setBrush(fill)
            border = QColor("#FFFFFF" if (is_playing_note or is_hovered) else amber.lighter(125))
            border.setAlpha(int(255 * lane_dim))
            p.setPen(QPen(border, 1.5 if is_playing_note else 1.0))
            p.drawRoundedRect(pill, 5.0, 5.0)

    def _draw_flying_query_notes(
        self,
        p: QPainter,
        left_card: QRectF,
        stage: QRectF,
        inner: QRectF,
    ) -> None:
        assert self._match is not None
        self._query_hitboxes = []
        if not self._query_notes:
            return

        album_origin = QPointF(left_card.center().x(), left_card.top() + left_card.height() * 0.35)
        key_off = self._match.key_offset_semitones
        cyan = QColor(PALETTE["accent_query"])
        emerald = QColor(PALETTE["accent_snap"])

        lane_dim = 0.35 if self._active_lane == "match" else 1.0
        ph = self._audio_playhead
        n_total = max(1, len(self._query_notes))

        for idx, note in enumerate(self._query_notes):
            stagger = 0.14 * (idx / n_total)
            local_t = max(
                0.0, min(1.0, (self._progress - stagger * 0.5) / max(0.2, 1.0 - stagger * 0.5))
            )

            q_u0 = float(np.clip((note.onset - self._q_origin) / self._q_span, 0.0, 1.0))
            q_u1 = float(np.clip((note.offset - self._q_origin) / self._q_span, 0.0, 1.0))
            orig_x0 = inner.left() + q_u0 * inner.width() * 0.88
            orig_x1 = inner.left() + q_u1 * inner.width() * 0.88
            orig_w = max(7.0, orig_x1 - orig_x0)
            orig_y = self._pitch_to_y(note.pitch_midi, stage)

            dst_x0 = inner.left() + q_u0 * inner.width()
            dst_x1 = inner.left() + q_u1 * inner.width()
            dst_w = max(7.0, dst_x1 - dst_x0)
            dst_y = self._pitch_to_y(note.pitch_midi - key_off, stage)

            if local_t < 0.30:
                u = _ease_out_back(local_t / 0.30)
                cx = album_origin.x() + (orig_x0 - album_origin.x()) * u
                cy = album_origin.y() + (orig_y - album_origin.y()) * u
                nw = 4.0 + (orig_w - 4.0) * min(1.0, u)
                nh = 4.0 + 6.0 * min(1.0, u)
                alpha = int(min(255, 70 + 185 * min(1.0, local_t / 0.15)))
                trail_start = album_origin
                color = QColor(cyan)
            else:
                u = _ease_in_out_cubic((local_t - 0.30) / 0.70)
                arc = -14.0 * math.sin(math.pi * u)
                cx = orig_x0 + (dst_x0 - orig_x0) * u
                cy = orig_y + (dst_y - orig_y) * u + arc
                nw = orig_w + (dst_w - orig_w) * u
                nh = 10.0
                alpha = 235
                trail_start = QPointF(orig_x0 + orig_w * 0.5, orig_y)

                snap_blend = max(0.0, (u - 0.75) / 0.25) if self._active_lane != "query" else 0.0
                color = QColor(
                    round(cyan.red() + (emerald.red() - cyan.red()) * snap_blend),
                    round(cyan.green() + (emerald.green() - cyan.green()) * snap_blend),
                    round(cyan.blue() + (emerald.blue() - cyan.blue()) * snap_blend),
                )

            pill = QRectF(cx, cy - nh * 0.5, nw, nh)
            self._query_hitboxes.append((pill, note, q_u0))

            is_playing_note = self._active_lane == "query" and ph is not None and (q_u0 - 0.015 <= ph <= q_u1 + 0.015)
            is_hovered = self._hover_target == ("query", idx)

            if 0.04 < local_t < 0.94:
                trail_alpha = int(55 * math.sin(math.pi * local_t) * lane_dim)
                trail_col = QColor(cyan)
                trail_col.setAlpha(trail_alpha)
                p.setPen(QPen(trail_col, 1.4))
                p.drawLine(trail_start, QPointF(cx + nw * 0.5, cy))

            eff_alpha = int((255 if is_playing_note else alpha) * lane_dim)
            draw_col = color.lighter(135) if is_playing_note else color

            grad = QRadialGradient(pill.center(), max(nw, 14.0) * (1.2 if is_playing_note else 0.8))
            glow = QColor(draw_col)
            glow.setAlpha(int(eff_alpha * (0.72 if (is_playing_note or is_hovered) else 0.38)))
            grad.setColorAt(0.0, glow)
            grad.setColorAt(1.0, QColor(draw_col.red(), draw_col.green(), draw_col.blue(), 0))
            p.setBrush(QBrush(grad))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(pill.adjusted(-4, -4, 4, 4), 8.0, 8.0)

            fill = QColor(draw_col)
            fill.setAlpha(eff_alpha)
            p.setBrush(fill)
            border = QColor("#FFFFFF" if (is_playing_note or is_hovered) else draw_col.lighter(135))
            border.setAlpha(eff_alpha)
            p.setPen(QPen(border, 1.6 if is_playing_note else 1.1))
            p.drawRoundedRect(pill, 4.5, 4.5)

    def _draw_audio_playhead(self, p: QPainter, stage: QRectF, inner: QRectF) -> None:
        if self._audio_playhead is None or self._active_lane is None:
            return
        x = inner.left() + self._audio_playhead * inner.width()
        col = QColor(
            PALETTE["accent_query"] if self._active_lane == "query" else PALETTE["accent_match"]
        )
        glow = QColor(col)
        glow.setAlpha(75)
        p.setPen(QPen(glow, 6.0))
        p.drawLine(QPointF(x, stage.top() + 20.0), QPointF(x, stage.bottom() - 8.0))
        p.setPen(QPen(col, 2.0))
        p.drawLine(QPointF(x, stage.top() + 20.0), QPointF(x, stage.bottom() - 8.0))

    def _pitch_to_y(self, pitch_midi: float, stage: QRectF) -> float:
        inner_top = stage.top() + 26.0
        inner_bot = stage.bottom() - 14.0
        span = max(1.0, self._pitch_max - self._pitch_min)
        norm = (pitch_midi - self._pitch_min) / span
        norm = max(0.0, min(1.0, norm))
        return inner_bot - norm * (inner_bot - inner_top)


class MatchVisualizerWidget(QWidget):
    """Tabbed match visualizer with clickable Note-Transfer Animation and A/B pattern switcher."""

    # Signals wired to MainWindow's AudioSegmentPlayer
    play_lane_requested = Signal(str, float)  # ("query" | "match", start_fraction [0..1])
    alternate_ab_requested = Signal()  # Play A then immediately play B back-to-back
    stop_audio_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating_slider = False
        self._has_match = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Dedicated A/B Pattern Audition & Switcher Bar
        ab_row = QHBoxLayout()
        ab_row.setSpacing(6)

        lbl_ab = QLabel("Compare Pattern:")
        lbl_ab.setObjectName("MutedLabel")
        ab_row.addWidget(lbl_ab)

        self.btn_play_a = QPushButton("▶ A: Query Pattern")
        self.btn_play_a.setEnabled(False)
        self.btn_play_a.setToolTip("Listen to the matched pattern in the Query song (switches live mid-phrase if B is playing)")
        self.btn_play_a.clicked.connect(lambda: self.play_lane_requested.emit("query", -1.0))
        ab_row.addWidget(self.btn_play_a)

        self.btn_play_b = QPushButton("▶ B: Matched Pattern")
        self.btn_play_b.setEnabled(False)
        self.btn_play_b.setToolTip("Listen to the matched pattern in the Resembling song (switches live mid-phrase if A is playing)")
        self.btn_play_b.clicked.connect(lambda: self.play_lane_requested.emit("match", -1.0))
        ab_row.addWidget(self.btn_play_b)

        self.btn_compare_ab = QPushButton("⇄ Play A → B")
        self.btn_compare_ab.setEnabled(False)
        self.btn_compare_ab.setToolTip("Play Query's pattern followed immediately by Matched Song's pattern back-to-back")
        self.btn_compare_ab.clicked.connect(self.alternate_ab_requested.emit)
        ab_row.addWidget(self.btn_compare_ab)

        self.btn_stop_ab = QPushButton("■ Stop")
        self.btn_stop_ab.setEnabled(False)
        self.btn_stop_ab.clicked.connect(self.stop_audio_requested.emit)
        ab_row.addWidget(self.btn_stop_ab)
        ab_row.addStretch(1)

        layout.addLayout(ab_row)

        self._tabs = QTabWidget()

        # Tab 1: Melodic Note-Transfer Animation
        anim_tab = QWidget()
        anim_layout = QVBoxLayout(anim_tab)
        anim_layout.setContentsMargins(8, 8, 8, 8)
        anim_layout.setSpacing(6)

        self.canvas = NoteTransferCanvas()
        self.canvas.set_progress_listener(self._on_canvas_progress)
        self.canvas.play_requested.connect(self.play_lane_requested.emit)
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

        # Tab 2: Aligned Pitch-Contour Overlay (clickable to seek!)
        contour_tab = QWidget()
        contour_layout = QVBoxLayout(contour_tab)
        contour_layout.setContentsMargins(8, 8, 8, 8)

        self._contour_plot = pg.PlotWidget()
        self._contour_plot.setBackground(PALETTE["bg_surface"])
        self._contour_plot.showGrid(x=True, y=True, alpha=0.18)
        self._contour_plot.addLegend(offset=(10, 10))
        self._contour_plot.setLabel(
            "bottom",
            "Normalized Match Progress (%) — Click anywhere to seek",
            color=PALETTE["text_secondary"],
        )
        self._contour_plot.setLabel("left", "Pitch (MIDI semitones)", color=PALETTE["text_secondary"])
        self._query_curve = self._contour_plot.plot(
            pen=pg.mkPen(PALETTE["accent_query"], width=2.2),
            name="A: Query (transposed to match key)",
        )
        self._match_curve = self._contour_plot.plot(
            pen=pg.mkPen(PALETTE["accent_match"], width=2.0, style=Qt.PenStyle.DashLine),
            name="B: Matched Song",
        )
        self._contour_playhead = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            pen=pg.mkPen(PALETTE["accent_snap"], width=2.0),
        )
        self._contour_playhead.hide()
        self._contour_plot.addItem(self._contour_playhead)
        self._contour_plot.scene().sigMouseClicked.connect(self._on_contour_clicked)
        contour_layout.addWidget(self._contour_plot)
        self._tabs.addTab(contour_tab, "📈 Aligned Pitch Contour")

        layout.addWidget(self._tabs, stretch=1)

        self.lbl_explanation = QLabel("Select a matched song from the table to inspect and A/B listen.")
        self.lbl_explanation.setObjectName("MutedLabel")
        self.lbl_explanation.setWordWrap(True)
        layout.addWidget(self.lbl_explanation)

    def show_match(self, query_title: str, match: MatchResult | None) -> None:
        self._has_match = match is not None
        self.btn_play_a.setEnabled(self._has_match)
        self.btn_play_b.setEnabled(self._has_match)
        self.btn_compare_ab.setEnabled(self._has_match)
        self.set_audio_state(None, None)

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
            q_transposed = match.aligned_query_pitch - np.float32(match.key_offset_semitones)
            self._query_curve.setData(qx, q_transposed)
            self._match_curve.setData(mx, match.aligned_match_pitch)
        else:
            self._query_curve.setData([], [])
            self._match_curve.setData([], [])

    def set_audio_state(self, active_lane: str | None, playhead_frac: float | None) -> None:
        """Sync A/B button highlights, canvas playhead, and contour plot playhead."""
        self.canvas.set_audio_state(active_lane, playhead_frac)
        self.btn_stop_ab.setEnabled(active_lane is not None)

        # Highlight active A or B button cleanly
        self.btn_play_a.setStyleSheet(
            f"border: 1.5px solid {PALETTE['accent_query']}; background-color: #16324A; color: #FFFFFF;"
            if active_lane == "query"
            else ""
        )
        self.btn_play_b.setStyleSheet(
            f"border: 1.5px solid {PALETTE['accent_match']}; background-color: #3D2B14; color: #FFFFFF;"
            if active_lane == "match"
            else ""
        )

        if active_lane is not None and playhead_frac is not None:
            col = PALETTE["accent_query"] if active_lane == "query" else PALETTE["accent_match"]
            self._contour_playhead.setPen(pg.mkPen(col, width=2.2))
            self._contour_playhead.setPos(playhead_frac * 100.0)
            self._contour_playhead.show()
        else:
            self._contour_playhead.hide()

    def _on_contour_clicked(self, event: object) -> None:
        if not self._has_match:
            return
        scene_pos = event.scenePos()  # type: ignore[attr-defined]
        vb = self._contour_plot.getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(scene_pos):
            return
        data_pt = vb.mapSceneToView(scene_pos)
        frac = float(np.clip(data_pt.x() / 100.0, 0.0, 0.95))
        lane = self.canvas._active_lane or "match"
        self.play_lane_requested.emit(lane, frac)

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
