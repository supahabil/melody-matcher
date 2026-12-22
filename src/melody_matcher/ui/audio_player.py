"""Glitch-free non-blocking audio segment playback for A/B listening.

Uses native macOS `/usr/bin/afplay` on Darwin (runs outside Python's GIL and uses
Apple's native CoreAudio resampler, avoiding PortAudio/GIL buffer underruns and
22.05 kHz -> 48 kHz speaker/AirPods glitches). Falls back to an explicitly pinned
`sounddevice.OutputStream` at the device's native sample rate on Linux/Windows.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, QTimer, Signal
from scipy.signal import resample_poly

from melody_matcher.ingestion.audio_loader import load_audio

logger = logging.getLogger(__name__)


def _prepare_clip(
    samples: np.ndarray,
    sample_rate: int,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> np.ndarray:
    """Slice `[start_sec, end_sec]`, clip safely, and apply a 10 ms anti-click fade."""
    if samples.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32)

    s_idx = max(0, round(start_sec * sample_rate))
    e_idx = len(samples) if end_sec is None else min(len(samples), round(end_sec * sample_rate))
    if e_idx <= s_idx:
        return np.zeros(0, dtype=np.float32)

    clip = np.clip(samples[s_idx:e_idx], -0.98, 0.98).astype(np.float32, copy=True)

    fade = min(len(clip) // 8, max(1, round(0.010 * sample_rate)))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        clip[:fade] *= ramp
        clip[-fade:] *= ramp[::-1]

    return np.ascontiguousarray(clip, dtype=np.float32)


class AudioSegmentPlayer(QObject):
    """Plays audio segments asynchronously with playhead ticks and instant stop."""

    position_changed = Signal(float)  # current position in original track seconds
    playback_finished = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._playing = False
        self._emit_playhead = True
        self._start_wall = 0.0
        self._origin_sec = 0.0
        self._duration_sec = 0.0

        # macOS afplay state
        self._proc: subprocess.Popen[bytes] | None = None
        self._tmp_wav: Path | None = None

        # Cross-platform OutputStream fallback state (pinned on self to prevent GC)
        self._sd_stream: object | None = None
        self._sd_clip: np.ndarray | None = None
        self._sd_cursor = 0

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
        emit_playhead: bool = True,
    ) -> bool:
        """Play a slice `[start_sec, end_sec]` of an in-memory waveform."""
        self.stop()
        clip = _prepare_clip(samples, sample_rate, start_sec=start_sec, end_sec=end_sec)
        if clip.size == 0:
            return False

        started = False
        if sys.platform == "darwin" and Path("/usr/bin/afplay").exists():
            started = self._start_afplay(clip, sample_rate)

        if not started:
            started = self._start_sounddevice(clip, sample_rate)

        if not started:
            return False

        self._playing = True
        self._emit_playhead = emit_playhead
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
            emit_playhead=False,
        )

    def stop(self) -> None:
        was_playing = self._playing
        self._playing = False
        self._timer.stop()

        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring afplay stop error: %s", exc)
            finally:
                self._proc = None

        if self._tmp_wav is not None:
            try:
                self._tmp_wav.unlink(missing_ok=True)
            except OSError:
                pass
            self._tmp_wav = None

        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()  # type: ignore[attr-defined]
                self._sd_stream.close()  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring OutputStream stop error: %s", exc)
            finally:
                self._sd_stream = None
                self._sd_clip = None
                self._sd_cursor = 0

        if was_playing:
            self.playback_finished.emit()

    def _start_afplay(self, clip: np.ndarray, sample_rate: int) -> bool:
        """Write slice to a temp PCM_16 WAV and play out-of-process with macOS afplay."""
        try:
            fd, tmp_name = tempfile.mkstemp(prefix="melody_play_", suffix=".wav")
            os.close(fd)
            wav_path = Path(tmp_name)
            sf.write(str(wav_path), clip, sample_rate, subtype="PCM_16")
            self._tmp_wav = wav_path
            self._proc = subprocess.Popen(
                ["/usr/bin/afplay", str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("macOS afplay failed (%s); trying sounddevice fallback.", exc)
            self.stop()
            return False

    def _start_sounddevice(self, clip: np.ndarray, sample_rate: int) -> bool:
        """Cross-platform fallback using a pinned OutputStream at the device's native rate."""
        try:
            import sounddevice as sd

            dev_info = sd.query_devices(kind="output")
            out_sr = round(float(dev_info.get("default_samplerate", 44_100)))
            if out_sr <= 0:
                out_sr = 44_100

            play_buf = clip
            if out_sr != sample_rate:
                g = gcd(out_sr, sample_rate)
                play_buf = resample_poly(clip, out_sr // g, sample_rate // g).astype(np.float32)

            self._sd_clip = np.ascontiguousarray(play_buf, dtype=np.float32)
            self._sd_cursor = 0

            def _callback(outdata: np.ndarray, frames: int, _time: object, _status: object) -> None:
                buf = self._sd_clip
                if buf is None:
                    outdata.fill(0.0)
                    raise sd.CallbackStop
                rem = len(buf) - self._sd_cursor
                if rem <= 0:
                    outdata.fill(0.0)
                    raise sd.CallbackStop
                n = min(frames, rem)
                outdata[:n, 0] = buf[self._sd_cursor : self._sd_cursor + n]
                if n < frames:
                    outdata[n:, 0] = 0.0
                self._sd_cursor += n

            stream = sd.OutputStream(
                samplerate=out_sr,
                channels=1,
                dtype="float32",
                blocksize=2048,
                latency="high",
                callback=_callback,
            )
            stream.start()
            self._sd_stream = stream
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Audio playback unavailable: %s", exc)
            self._sd_clip = None
            return False

    def _on_tick(self) -> None:
        if not self._playing:
            return
        if self._proc is not None and self._proc.poll() is not None:
            self.stop()
            return
        elapsed = time.monotonic() - self._start_wall
        if elapsed >= self._duration_sec + 0.08:
            self.stop()
            return
        if self._emit_playhead:
            self.position_changed.emit(self._origin_sec + elapsed)
