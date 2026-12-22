"""Audio file and URL loading with optional pre-slicing for CPU efficiency."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


@dataclass(slots=True)
class AudioData:
    """Loaded mono audio waveform normalized to [-1, 1]."""

    samples: np.ndarray  # shape (N,), float32
    sample_rate: int
    duration: float
    source_path: str
    title: str
    offset_sec: float = 0.0  # Original start offset if pre-sliced


def is_url(value: str | Path) -> bool:
    """Return True if the input string looks like an HTTP(S) media URL."""
    if isinstance(value, Path):
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def normalize_audio(samples: np.ndarray) -> np.ndarray:
    """Convert waveform to mono float32 and peak-normalize safely."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1 if arr.shape[1] <= 8 else 0).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1e-6:
        arr = arr / peak
    return arr


def load_audio(
    source: str | Path,
    *,
    target_sr: int = 22_050,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> AudioData:
    """Load a local audio file or URL into a mono float32 AudioData container.

    If start_sec / end_sec are provided, only that time span is loaded to avoid
    wasting CPU cycles during downstream pitch extraction or vocal separation.
    """
    if is_url(source):
        return load_audio_from_url(
            str(source),
            target_sr=target_sr,
            start_sec=start_sec,
            end_sec=end_sec,
        )

    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    offset = max(0.0, float(start_sec)) if start_sec is not None else 0.0
    duration: float | None = None
    if end_sec is not None:
        if end_sec <= offset:
            raise ValueError(f"end_sec ({end_sec}) must be greater than start_sec ({offset})")
        duration = float(end_sec - offset)

    samples: np.ndarray
    sr: int

    # Prefer librosa (handles WAV, MP3, FLAC, OGG, M4A via soundfile/audioread)
    try:
        import librosa

        y, sr_loaded = librosa.load(
            str(path),
            sr=target_sr,
            mono=True,
            offset=offset,
            duration=duration,
        )
        samples = normalize_audio(y)
        sr = int(sr_loaded)
    except ImportError:
        # Lightweight fallback using soundfile + scipy resample (for minimal installs)
        import soundfile as sf
        from scipy.signal import resample_poly

        info = sf.info(str(path))
        start_frame = int(offset * info.samplerate)
        frames = int(duration * info.samplerate) if duration is not None else -1
        y, sr_orig = sf.read(str(path), start=start_frame, frames=frames, dtype="float32")
        y = normalize_audio(y)
        if sr_orig != target_sr and y.size > 0:
            from math import gcd

            g = gcd(target_sr, sr_orig)
            y = resample_poly(y, target_sr // g, sr_orig // g).astype(np.float32)
        samples = normalize_audio(y)
        sr = target_sr

    actual_dur = float(len(samples) / sr) if sr > 0 else 0.0
    return AudioData(
        samples=samples,
        sample_rate=sr,
        duration=actual_dur,
        source_path=str(path),
        title=path.stem,
        offset_sec=offset,
    )


def load_audio_from_url(
    url: str,
    *,
    target_sr: int = 22_050,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> AudioData:
    """Download audio stream from a media URL using yt-dlp and optionally slice via ffmpeg."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required to ingest media URLs. Install with `pip install yt-dlp`."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="melody_matcher_url_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        out_tmpl = str(tmp_path / "audio.%(ext)s")
        has_ffmpeg = shutil.which("ffmpeg") is not None
        ydl_opts: dict[str, object] = {
            "format": "bestaudio/best" if has_ffmpeg else "bestaudio[ext=m4a]/bestaudio/best",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        if has_ffmpeg:
            ydl_opts["postprocessors"] = [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "0",
                }
            ]

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = str(info.get("title") or "URL Track")

        downloaded = list(tmp_path.glob("audio.*"))
        if not downloaded:
            raise RuntimeError(f"yt-dlp did not produce an audio file for URL: {url}")
        audio_file = downloaded[0]

        # If ffmpeg is present and slicing is requested, slice cleanly before decoding
        if shutil.which("ffmpeg") and (start_sec is not None or end_sec is not None):
            sliced_wav = tmp_path / "sliced.wav"
            cmd = ["ffmpeg", "-y", "-v", "error"]
            if start_sec is not None and start_sec > 0:
                cmd += ["-ss", f"{start_sec:.3f}"]
            cmd += ["-i", str(audio_file)]
            if end_sec is not None:
                dur = end_sec - (start_sec or 0.0)
                if dur <= 0:
                    raise ValueError("end_sec must be greater than start_sec")
                cmd += ["-t", f"{dur:.3f}"]
            cmd += ["-ac", "1", "-ar", str(target_sr), str(sliced_wav)]
            subprocess.run(cmd, check=True)
            loaded = load_audio(sliced_wav, target_sr=target_sr)
            loaded.offset_sec = float(start_sec or 0.0)
        else:
            loaded = load_audio(
                audio_file,
                target_sr=target_sr,
                start_sec=start_sec,
                end_sec=end_sec,
            )

        loaded.source_path = url
        loaded.title = title
        return loaded
