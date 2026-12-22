"""Optional vocal/harmonic signal isolation optimized for standard CPUs."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def isolate_melodic_signal(
    samples: np.ndarray,
    sample_rate: int,
    *,
    use_vocal_separation: bool = False,
    use_hpss_harmonic: bool = True,
) -> np.ndarray:
    """Optionally isolate vocals or harmonic content before pitch tracking.

    - If `use_vocal_separation=True` and `demucs` is installed, extracts the vocal stem.
      Recommended for short user-selected clips (5-20s) on CPU.
    - Otherwise, if `use_hpss_harmonic=True`, applies fast Harmonic-Percussive Source
      Separation (HPSS) to suppress drums/transients before f0 estimation.
    """
    y = np.asarray(samples, dtype=np.float32)
    if y.size == 0:
        return y

    if use_vocal_separation:
        vocals = _try_demucs_vocals(y, sample_rate)
        if vocals is not None:
            return vocals
        logger.warning(
            "Vocal separation requested but `demucs` is unavailable; falling back to HPSS."
        )

    if use_hpss_harmonic:
        try:
            import librosa

            harmonic, _ = librosa.effects.hpss(y)
            return np.asarray(harmonic, dtype=np.float32)
        except ImportError:
            return y

    return y


def _try_demucs_vocals(samples: np.ndarray, sample_rate: int) -> np.ndarray | None:
    """Attempt Demucs vocal stem extraction if `demucs` and `torch` are installed."""
    try:
        from math import gcd

        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
        from scipy.signal import resample_poly
    except ImportError:
        return None

    model = get_model("htdemucs")
    model.eval()
    target_sr = int(model.samplerate)

    y = samples
    if sample_rate != target_sr:
        g = gcd(target_sr, sample_rate)
        y = resample_poly(y, target_sr // g, sample_rate // g).astype(np.float32)

    # Demucs expects shape (batch, channels=2, time)
    stereo = np.stack([y, y], axis=0)
    wav_tensor = torch.from_numpy(stereo).unsqueeze(0)

    with torch.no_grad():
        sources = apply_model(model, wav_tensor, device="cpu", progress=False)[0]

    vocals_idx = model.sources.index("vocals")
    vocals = sources[vocals_idx].mean(dim=0).cpu().numpy().astype(np.float32)

    if target_sr != sample_rate:
        g = gcd(sample_rate, target_sr)
        vocals = resample_poly(vocals, sample_rate // g, target_sr // g).astype(np.float32)

    peak = float(np.max(np.abs(vocals))) if vocals.size > 0 else 0.0
    if peak > 1e-6:
        vocals = vocals / peak
    return vocals
