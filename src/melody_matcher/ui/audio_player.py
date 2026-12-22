"""Lightweight non-blocking audio segment playback for A/B listening of query vs matched clips."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from melody_matcher.ingestion.audio_loader import load_audio

logger = logging.getLogger(__name__)


class AudioSegmentPlayer(QObject):
    """Plays mono/stereo audio segments asynchronously via `sounddevice` with playhead ticks."""

    position_changed = Signal(float)  # current position in original track seconds
    playback_finished = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._playing = False
        self._start_wall = 0.0
        self._origin_sec = 0.0
        self._duration_sec = 0.0

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._on_tick)

    @property
    def is_playing(self) -> bool:
        return self._playing

    def play_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        start_sec: float = 0.0,
        end_sec: float | None = None,
    ) -> bool:
        """Play a slice `[start_sec, end_sec]` of an in-memory waveform."""
        self.stop()
        if samples.size == 0 or sample_rate <= 0:
            return False

        s_idx = max(0, round(start_sec * sample_rate))
        e_idx = len(samples) if end_sec is None else min(len(samples), round(end_sec * sample_rate))
        if e_idx <= s_idx:
            return False

        clip = np.ascontiguousarray(samples[s_idx:e_idx], dtype=np.float32)
        try:
            import sounddevice as sd

            sd.play(clip, samplerate=sample_rate, blocking=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Audio playback unavailable: %s", exc)
            return False

        self._playing = True
        self._origin_sec = float(start_sec)
        self._duration_sec = float(len(clip) / sample_rate)
        self._start_wall = time.monotonic()
        self._timer.start()
        return True

    def play_file_segment(
        self,
        path: str | Path,
        *,
        start_sec: float = 0.0,
        end_sec: float | None = None,
    ) -> bool:
        """Load and play `[start_sec, end_sec]` from an audio file on disk."""
        try:
            audio = load_audio(path, start_sec=start_sec, end_sec=end_sec)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load audio for playback (%s): %s", path, exc)
            return False
        return self.play_samples(
            audio.samples,
            audio.sample_rate,
            start_sec=0.0,
            end_sec=audio.duration,
        )

    def stop(self) -> None:
        if self._playing:
            self._playing = False
            self._timer.stop()
            try:
                import sounddevice as sd

                sd.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring sounddevice stop error: %s", exc)
            self.playback_finished.emit()

    def _on_tick(self) -> None:
        if not self._playing:
            return
        elapsed = time.monotonic() - self._start_wall
        if elapsed >= self._duration_sec:
            self.stop()
            return
        self.position_changed.emit(self._origin_sec + elapsed)
