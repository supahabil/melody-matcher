"""Interactive waveform viewer with draggable [start, end] region selection and playhead."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from melody_matcher.ui.theme import PALETTE


class WaveformWidget(QWidget):
    """Displays an audio waveform envelope and a draggable time-range selector."""

    region_changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._duration = 0.0
        self._updating_region = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._plot = pg.PlotWidget()
        self._plot.setBackground(PALETTE["bg_surface"])
        self._plot.showGrid(x=True, y=False, alpha=0.18)
        self._plot.setMenuEnabled(False)
        self._plot.setMouseEnabled(x=True, y=False)
        self._plot.hideAxis("left")
        self._plot.setLabel("bottom", "Time (s)", color=PALETTE["text_secondary"])
        self._plot.getAxis("bottom").setPen(PALETTE["border"])
        self._plot.getAxis("bottom").setTextPen(PALETTE["text_secondary"])
        self._plot.setMinimumHeight(115)
        self._plot.setMaximumHeight(145)

        self._upper_curve = self._plot.plot(pen=pg.mkPen(PALETTE["accent_query"], width=1.1))
        self._lower_curve = self._plot.plot(pen=pg.mkPen(PALETTE["accent_query"], width=1.1))
        self._fill = pg.FillBetweenItem(
            self._upper_curve,
            self._lower_curve,
            brush=pg.mkBrush(56, 189, 248, 55),
        )
        self._plot.addItem(self._fill)

        self._region = pg.LinearRegionItem(
            values=(0.0, 10.0),
            brush=pg.mkBrush(99, 102, 241, 55),
            hoverBrush=pg.mkBrush(99, 102, 241, 80),
            pen=pg.mkPen(PALETTE["accent_query"], width=1.8),
            movable=True,
        )
        self._region.sigRegionChanged.connect(self._on_region_moved)
        self._region.hide()
        self._plot.addItem(self._region)

        self._playhead = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            pen=pg.mkPen(PALETTE["accent_snap"], width=2.0),
        )
        self._playhead.hide()
        self._plot.addItem(self._playhead)

        layout.addWidget(self._plot)

    def set_waveform(self, samples: np.ndarray, sample_rate: int) -> None:
        """Render a downsampled min/max audio envelope and initialize the region selector."""
        if samples.size == 0 or sample_rate <= 0:
            self.clear()
            return

        self._duration = float(len(samples) / sample_rate)
        num_bins = min(2400, max(200, len(samples) // 64))
        usable = (len(samples) // num_bins) * num_bins
        if usable == 0:
            times = np.linspace(0.0, self._duration, len(samples), dtype=np.float32)
            self._upper_curve.setData(times, np.abs(samples))
            self._lower_curve.setData(times, -np.abs(samples))
        else:
            reshaped = samples[:usable].reshape(num_bins, -1)
            hi = np.max(reshaped, axis=1)
            lo = np.min(reshaped, axis=1)
            times = np.linspace(0.0, self._duration, num_bins, dtype=np.float32)
            self._upper_curve.setData(times, hi)
            self._lower_curve.setData(times, lo)

        self._plot.setXRange(0.0, self._duration, padding=0.01)
        self._plot.setYRange(-1.05, 1.05, padding=0.0)
        self._region.setBounds((0.0, self._duration))

        # Default selection: first ~18s (or full clip if shorter than 25s)
        default_end = self._duration if self._duration <= 25.0 else min(22.0, self._duration)
        self.set_region(0.0, default_end, visible=True)

    def set_region(self, start_sec: float, end_sec: float, *, visible: bool = True) -> None:
        if self._duration <= 0.0:
            return
        s = max(0.0, min(self._duration, float(start_sec)))
        e = max(s + 0.2, min(self._duration, float(end_sec)))
        self._updating_region = True
        try:
            self._region.setRegion((s, e))
            self._region.setVisible(visible)
        finally:
            self._updating_region = False

    def set_region_visible(self, visible: bool) -> None:
        self._region.setVisible(visible and self._duration > 0.0)

    def get_region(self) -> tuple[float, float]:
        s, e = self._region.getRegion()
        return float(s), float(e)

    def set_playhead(self, seconds: float | None) -> None:
        if seconds is None:
            self._playhead.hide()
        else:
            self._playhead.setPos(float(seconds))
            self._playhead.show()

    def clear(self) -> None:
        self._duration = 0.0
        self._upper_curve.setData([], [])
        self._lower_curve.setData([], [])
        self._region.hide()
        self._playhead.hide()

    def _on_region_moved(self) -> None:
        if self._updating_region:
            return
        s, e = self._region.getRegion()
        self.region_changed.emit(float(s), float(e))
