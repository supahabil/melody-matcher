"""Headless PySide6 GUI smoke tests verifying MainWindow, WaveformWidget, and Note-Transfer Canvas."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from melody_matcher.models import AlignmentMode, MatchResult

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_mainwindow_and_note_transfer_animation_render_offscreen(tmp_path: Path) -> None:
    """Verify the PySide6 desktop window and 3-phase Note-Transfer Animation render cleanly."""
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")

    from melody_matcher.ui.main_window import MainWindow
    from melody_matcher.ui.theme import DARK_STYLESHEET

    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    app.setStyleSheet(DARK_STYLESHEET)

    win = MainWindow(index_dir=tmp_path / "gui_idx")
    win.resize(1280, 800)

    # 1. Test waveform rendering & region selection
    sr = 22_050
    t = np.linspace(0.0, 12.0, 12 * sr, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    win.waveform.set_waveform(sine, sr)
    s, e = win.waveform.get_region()
    assert e > s

    # 2. Populate a realistic MatchResult with aligned query & match pitch contours
    qt = np.linspace(45.0, 63.0, 180, dtype=np.float32)
    qp = np.repeat(np.array([69, 67, 64, 62, 60, 64, 67, 69, 72], dtype=np.float32), 20)
    mt = np.linspace(30.0, 50.0, 180, dtype=np.float32)
    mp = qp - np.float32(5.0)

    match = MatchResult(
        track_id="tom_petty",
        title="I Won't Back Down",
        artist="Tom Petty",
        source_path="",
        source_type="audio",
        similarity_score=0.72,
        query_start_sec=45.0,
        query_end_sec=63.0,
        match_start_sec=30.0,
        match_end_sec=50.0,
        key_offset_semitones=5.0,
        tempo_ratio=1.11,
        pitch_mae_semitones=0.35,
        explanation="[Hybrid: Melody 68% + Harmony 72%] Exact Perfect 4th match",
        alignment_mode=AlignmentMode.SUBSEQUENCE_DTW,
        aligned_query_times=qt,
        aligned_query_pitch=qp,
        aligned_match_times=mt,
        aligned_match_pitch=mp,
    )

    win.populate_matches([match])
    assert win.table.rowCount() == 1
    assert win.table.item(0, 2).text() == "I Won't Back Down"

    # 3. Render NoteTransferCanvas at Departure (10%), Flight/Morph (55%), and Snap Lock (100%)
    canvas = win.visualizer.canvas
    for progress in (0.10, 0.55, 1.00):
        canvas.set_progress(progress)
        pix = canvas.grab()
        assert not pix.isNull()
        assert pix.width() >= 300 and pix.height() >= 250

    # 4. Verify interactive hit-testing (left album -> 'query', right album -> 'match', note pills)
    #    and A/B playhead illumination rendering
    lane_l, frac_l, _, _ = canvas._hit_test(canvas._left_card.center())
    lane_r, frac_r, _, _ = canvas._hit_test(canvas._right_card.center())
    assert lane_l == "query" and frac_l == 0.0
    assert lane_r == "match" and frac_r == 0.0
    assert canvas._query_hitboxes and canvas._target_hitboxes

    first_note_rect = canvas._query_hitboxes[0][0]
    lane_n, frac_n, tip_n, _ = canvas._hit_test(first_note_rect.center())
    assert lane_n == "query" and 0.0 <= frac_n <= 1.0 and tip_n is not None

    win.visualizer.set_audio_state("query", 0.35)
    assert not canvas.grab().isNull()
    win.visualizer.set_audio_state("match", 0.65)
    assert not canvas.grab().isNull()
    win.visualizer.set_audio_state(None, None)

    canvas.pause()
    win.close()


def test_audio_segment_player_prepare_clip_fades_and_bounds() -> None:
    """Verify audio slice preparation clips safely and applies smooth anti-click fades."""
    pytest.importorskip("PySide6.QtCore")
    from melody_matcher.ui.audio_player import _prepare_clip

    sr = 22_050
    sig = np.ones(sr * 5, dtype=np.float32) * 1.5  # intentionally hot
    clip = _prepare_clip(sig, sr, start_sec=1.0, end_sec=3.0)
    assert len(clip) == sr * 2
    assert float(np.max(clip)) <= 0.981
    assert float(clip[0]) == 0.0
    assert float(clip[-1]) == 0.0
    assert float(clip[len(clip) // 2]) == pytest.approx(0.98, abs=1e-3)
