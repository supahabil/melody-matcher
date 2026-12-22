"""Microphone audio capture for Query-by-Humming / Singing (QbH)."""

from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np

from melody_matcher.ingestion.audio_loader import AudioData, normalize_audio


class MicRecorder:
    """Non-blocking mono microphone recorder backed by `sounddevice`."""

    def __init__(
        self,
        *,
        sample_rate: int = 22_050,
        max_duration_sec: float = 20.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.max_duration_sec = float(max_duration_sec)
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream: object | None = None
        self._recording = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self, *, level_callback: Callable[[float], None] | None = None) -> None:
        """Begin capturing mono audio from the default system microphone."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is required for microphone recording. "
                "Install with `pip install 'melody-matcher[ui]'`."
            ) from exc

        with self._lock:
            self._chunks.clear()
            self._recording = True

        max_samples = int(self.max_duration_sec * self.sample_rate)

        def _callback(indata: np.ndarray, _frames: int, _time: object, _status: object) -> None:
            if not self._recording:
                return
            mono = indata[:, 0].copy().astype(np.float32)
            if level_callback is not None and mono.size > 0:
                rms = float(np.sqrt(np.mean(mono * mono)))
                level_callback(min(1.0, rms * 6.0))
            with self._lock:
                total = sum(c.size for c in self._chunks)
                if total < max_samples:
                    self._chunks.append(mono)

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=_callback,
        )
        stream.start()
        self._stream = stream

    def stop(self) -> AudioData:
        """Stop recording, trim leading/trailing silence, and return an AudioData object."""
        self._recording = False
        if self._stream is not None:
            try:
                self._stream.stop()  # type: ignore[attr-defined]
                self._stream.close()  # type: ignore[attr-defined]
            finally:
                self._stream = None

        with self._lock:
            if not self._chunks:
                samples = np.zeros(0, dtype=np.float32)
            else:
                samples = np.concatenate(self._chunks).astype(np.float32)
            self._chunks.clear()

        samples = _trim_silence(samples, self.sample_rate)
        samples = normalize_audio(samples)
        dur = float(len(samples) / self.sample_rate) if self.sample_rate > 0 else 0.0
        return AudioData(
            samples=samples,
            sample_rate=self.sample_rate,
            duration=dur,
            source_path="<microphone>",
            title="Microphone Recording",
            offset_sec=0.0,
        )


def _trim_silence(samples: np.ndarray, sr: int, *, threshold_ratio: float = 0.05) -> np.ndarray:
    """Trim quiet leading/trailing breaths while keeping a small 100 ms cushion."""
    if samples.size == 0:
        return samples
    frame = max(256, sr // 20)
    n_frames = len(samples) // frame
    if n_frames < 3:
        return samples
    reshaped = samples[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-4:
        return samples
    active = np.flatnonzero(rms >= peak_rms * threshold_ratio)
    if active.size == 0:
        return samples
    pad = 2
    s_idx = max(0, (int(active[0]) - pad) * frame)
    e_idx = min(len(samples), (int(active[-1]) + 1 + pad) * frame)
    return samples[s_idx:e_idx]
