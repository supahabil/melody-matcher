"""Audio file and URL loading with optional pre-slicing for CPU efficiency."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    """Remove terminal ANSI color escape codes from error strings."""
    return _ANSI_ESCAPE_RE.sub("", text).strip()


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
    """Download audio stream from a media URL using yt-dlp with macOS/403 fallbacks."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required to ingest media URLs. Install with `pip install yt-dlp`."
        ) from exc

    has_ffmpeg = shutil.which("ffmpeg") is not None
    has_afconvert = Path("/usr/bin/afconvert").exists()

    # Format preference: when ffmpeg is absent on macOS, prefer AAC/m4a/mp4 so CoreAudio/afconvert decodes natively
    fmt_pref = (
        "bestaudio/best"
        if has_ffmpeg
        else "bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/18/best[ext=mp4]/bestaudio/best"
    )

    # Ordered fallback strategies: format 18 (MP4/AAC) avoids YouTube 403s on audio-only streams
    # and converts cleanly to mono WAV via macOS afconvert / ffmpeg.
    strategies: list[dict[str, object]] = [
        {"format": "18/best[ext=mp4]/bestaudio[ext=m4a]/best"},
        {"format": fmt_pref},
        {"format": "bestaudio/best", "extractor_args": {"youtube": {"player_client": ["android", "ios"]}}},
    ]

    with tempfile.TemporaryDirectory(prefix="melody_matcher_url_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        title = "URL Track"
        audio_file: Path | None = None
        last_error: str = ""

        for extra_opts in strategies:
            # Clean up any partial artifacts from previous attempts
            for old in tmp_path.glob("audio.*"):
                old.unlink(missing_ok=True)

            ydl_opts: dict[str, object] = {
                "outtmpl": str(tmp_path / "audio.%(ext)s"),
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "nocolor": True,
                **extra_opts,
            }
            if has_ffmpeg:
                ydl_opts["postprocessors"] = [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "wav",
                        "preferredquality": "0",
                    }
                ]

            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                    title = str(info.get("title") or "URL Track")
                downloaded = sorted(tmp_path.glob("audio.*"))
                if downloaded:
                    audio_file = downloaded[0]
                    break
            except Exception as exc:  # noqa: BLE001
                last_error = strip_ansi(str(exc))
                continue

        if audio_file is None:
            raise RuntimeError(
                f"Could not download audio from URL ({last_error or 'unknown error'}).\n\n"
                "Tip: YouTube occasionally blocks automated downloads for some music videos. "
                "Try another video link for the same song or load a local WAV/MP3 file."
            )

        # Convert to clean mono WAV via ffmpeg or macOS built-in afconvert when available
        if has_ffmpeg and (start_sec is not None or end_sec is not None):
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
        elif has_afconvert and audio_file.suffix.lower() != ".wav":
            converted_wav = tmp_path / "converted.wav"
            res = subprocess.run(
                [
                    "/usr/bin/afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    f"LEI16@{target_sr}",
                    "-c",
                    "1",
                    str(audio_file),
                    str(converted_wav),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            target_file = converted_wav if res.returncode == 0 and converted_wav.exists() else audio_file
            loaded = load_audio(
                target_file,
                target_sr=target_sr,
                start_sec=start_sec,
                end_sec=end_sec,
            )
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
