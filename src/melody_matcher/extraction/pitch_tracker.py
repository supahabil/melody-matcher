"""CPU-friendly pitch contour extraction from polyphonic and monophonic audio.

Supports:
  - `salience` (default for polyphonic songs): MELODIA-inspired CQT Harmonic
    Summation + spectral whitening + Viterbi predominant melody tracking.
    Works on full-mix rock/metal, piano, guitar, and covers ~5-10x faster than pYIN.
  - `pyin` (default for solo vocals / future mic QbH): librosa.pyin monophonic f0.
  - `basic_pitch` (optional Spotify basic-pitch ONNX): neural note transcription
    with skyline filtering.
  - `yin_fallback`: pure-NumPy/SciPy YIN estimator when librosa is unavailable.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from melody_matcher.config import ExtractionConfig
from melody_matcher.extraction.postprocess import clean_pitch_contour, segment_contour_to_notes
from melody_matcher.extraction.separator import isolate_melodic_signal
from melody_matcher.ingestion.midi_loader import notes_to_melody_sequence
from melody_matcher.models import MelodySequence, NoteEvent
from melody_matcher.representation.chroma import extract_sharpened_chroma

logger = logging.getLogger(__name__)


def hz_to_midi(f0_hz: np.ndarray) -> np.ndarray:
    """Convert frequency in Hz to fractional MIDI note numbers (NaN for <= 0)."""
    f0 = np.asarray(f0_hz, dtype=np.float32)
    out = np.full_like(f0, np.nan, dtype=np.float32)
    mask = np.isfinite(f0) & (f0 > 0.0)
    out[mask] = 69.0 + 12.0 * np.log2(f0[mask] / 440.0)
    return out


def extract_melody_from_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    track_id: str,
    config: ExtractionConfig | None = None,
    backend: str = "auto",  # "auto" | "salience" | "pyin" | "basic_pitch" | "yin_fallback"
    source_type: str = "audio",
    time_offset_sec: float = 0.0,
) -> MelodySequence:
    """Extract a cleaned, uniform-grid MelodySequence from mono audio samples."""
    cfg = config or ExtractionConfig()
    y = np.asarray(samples, dtype=np.float32)
    duration = float(len(y) / sample_rate) if sample_rate > 0 else 0.0

    if y.size == 0 or duration <= 0.0:
        return MelodySequence(
            track_id=track_id,
            times=np.zeros(0, dtype=np.float32),
            pitch_midi=np.zeros(0, dtype=np.float32),
            voicing=np.zeros(0, dtype=np.float32),
            duration=0.0,
            frame_rate_hz=cfg.contour_frame_rate_hz,
            notes=[],
            source_type=source_type,
        )

    # Optional vocal/harmonic isolation (skipped for solo mic singing)
    if source_type != "mic":
        y = isolate_melodic_signal(
            y,
            sample_rate,
            use_vocal_separation=cfg.use_vocal_separation,
            use_hpss_harmonic=cfg.use_hpss_harmonic,
        )

    chosen = backend
    if chosen == "auto":
        chosen = "pyin" if source_type == "mic" else "salience"

    if chosen == "basic_pitch":
        seq = _try_extract_basic_pitch(
            y, sample_rate, track_id=track_id, cfg=cfg, source_type=source_type
        )
        if seq is not None:
            if time_offset_sec != 0.0:
                seq.times = seq.times + np.float32(time_offset_sec)
            return seq
        logger.warning("basic-pitch unavailable; falling back to harmonic salience.")
        chosen = "salience"

    if chosen == "salience":
        try:
            times, pitch_raw, voicing_raw = _extract_harmonic_salience(y, sample_rate, cfg)
        except ImportError:
            logger.warning("librosa unavailable; using pure-NumPy YIN fallback.")
            times, pitch_raw, voicing_raw = _extract_yin_fallback(y, sample_rate, cfg)
    elif chosen == "pyin":
        try:
            times, pitch_raw, voicing_raw = _extract_pyin(y, sample_rate, cfg)
        except ImportError:
            logger.warning("librosa unavailable; using pure-NumPy YIN fallback.")
            times, pitch_raw, voicing_raw = _extract_yin_fallback(y, sample_rate, cfg)
    else:
        times, pitch_raw, voicing_raw = _extract_yin_fallback(y, sample_rate, cfg)

    # Resample onto exact uniform contour_frame_rate_hz grid
    grid_times, grid_pitch, grid_voicing = _resample_contour_to_grid(
        times,
        pitch_raw,
        voicing_raw,
        duration=duration,
        frame_rate_hz=cfg.contour_frame_rate_hz,
    )

    clean_pitch, clean_voicing = clean_pitch_contour(
        grid_pitch,
        grid_voicing,
        frame_rate_hz=cfg.contour_frame_rate_hz,
        config=cfg,
    )
    if time_offset_sec != 0.0:
        grid_times = grid_times + np.float32(time_offset_sec)

    notes = segment_contour_to_notes(grid_times, clean_pitch, clean_voicing, config=cfg)

    chroma_arr: np.ndarray | None = None
    chroma_times: np.ndarray | None = None
    if cfg.extract_chroma and source_type != "mic":
        extracted_c = extract_sharpened_chroma(
            y,
            sample_rate,
            config=cfg,
            time_offset_sec=time_offset_sec,
        )
        if extracted_c is not None:
            chroma_arr, chroma_times = extracted_c

    return MelodySequence(
        track_id=track_id,
        times=grid_times,
        pitch_midi=clean_pitch,
        voicing=clean_voicing,
        duration=duration,
        frame_rate_hz=cfg.contour_frame_rate_hz,
        notes=notes,
        source_type=source_type,
        chroma=chroma_arr,
        chroma_times=chroma_times,
        chroma_frame_rate_hz=cfg.chroma_frame_rate_hz,
    )


def _extract_harmonic_salience(
    y: np.ndarray,
    sr: int,
    cfg: ExtractionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MELODIA-inspired polyphonic predominant melody tracker using CQT harmonic salience + Viterbi.

    Robustly tracks lead guitar riffs, piano melodies, and vocal hooks inside dense
    polyphonic mixes without collapsing to unvoiced like monophonic pYIN.
    """
    import librosa

    bins_per_semitone = 3  # 33-cent pitch resolution
    bins_per_octave = 12 * bins_per_semitone
    hop_length = max(64, round(sr / cfg.contour_frame_rate_hz))

    fmin_midi = float(69.0 + 12.0 * np.log2(cfg.fmin_hz / 440.0))
    fmax_midi = float(69.0 + 12.0 * np.log2(cfg.fmax_hz / 440.0))
    n_melody_bins = max(bins_per_octave, round((fmax_midi - fmin_midi) * bins_per_semitone))

    # Harmonics h = 1..6 in log-frequency bins
    harmonics = [1, 2, 3, 4, 5, 6]
    h_weights = [1.0, 0.80, 0.64, 0.51, 0.41, 0.33]
    h_shifts = [round(bins_per_octave * np.log2(h)) for h in harmonics]
    max_shift = max(h_shifts)

    # Cap total CQT bins strictly below Nyquist
    nyquist_midi = float(69.0 + 12.0 * np.log2((0.46 * sr) / 440.0))
    max_cqt_bins = max(n_melody_bins, int((nyquist_midi - fmin_midi) * bins_per_semitone))
    total_cqt_bins = min(max_cqt_bins, n_melody_bins + max_shift)

    # Pad hop_length to multiple of 2^(num_octaves - 1) if needed? librosa.cqt handles arbitrary hops
    cqt = np.abs(
        librosa.cqt(
            y,
            sr=sr,
            hop_length=hop_length,
            fmin=cfg.fmin_hz,
            n_bins=total_cqt_bins,
            bins_per_octave=bins_per_octave,
        )
    ).astype(np.float32)

    n_frames = cqt.shape[1]
    times = librosa.times_like(cqt, sr=sr, hop_length=hop_length).astype(np.float32)
    if n_frames == 0:
        return times, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    # Log-magnitude compression + local spectral whitening along frequency (removes broadband mud)
    log_mag = np.log1p(25.0 * cqt)
    bg = median_filter(log_mag, size=(bins_per_octave + 1, 1), mode="nearest")
    whitened = np.maximum(np.float32(0.0), log_mag - np.float32(0.85) * bg)

    # Harmonic summation over melody pitch range (translation-equivariant across key shifts)
    salience = np.zeros((n_melody_bins, n_frames), dtype=np.float32)
    for shift, w in zip(h_shifts, h_weights):
        end_bin = min(total_cqt_bins, n_melody_bins + shift)
        usable = end_bin - shift
        if usable > 0:
            salience[:usable, :] += np.float32(w) * whitened[shift:end_bin, :]

    # Fundamental-presence gate: suppresses sub-octave ghost peaks (f0/2) whose even
    # harmonics align with f0 while their actual fundamental bin is silent.
    base_energy = whitened[:n_melody_bins, :]
    fund_gate = np.float32(0.25) + np.float32(0.75) * (
        base_energy / (base_energy + np.float32(0.25))
    )
    salience *= fund_gate

    # Frame energy & peak-to-median prominence for reliable voicing detection
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    if len(rms) < n_frames:
        rms = np.pad(rms, (0, n_frames - len(rms)), mode="edge")
    else:
        rms = rms[:n_frames]
    rms_ref = float(np.percentile(rms, 90)) + 1e-8

    # Normalize salience per frame so Viterbi scores are scale-consistent across quiet/loud passages
    frame_max = np.max(salience, axis=0)
    frame_med = np.median(salience, axis=0)
    prominence = (frame_max - frame_med) / (frame_med + 0.35)
    sal_norm = salience / np.maximum(frame_max[None, :], np.float32(1e-6))

    # Vectorized Viterbi tracking across pitch bins to suppress frame-to-frame octave glitches
    max_jump_bins = 15 * bins_per_semitone  # +/- 15 semitones per 50ms frame
    dp = np.zeros((n_melody_bins, n_frames), dtype=np.float32)
    ptr = np.zeros((n_melody_bins, n_frames), dtype=np.int16)
    dp[:, 0] = sal_norm[:, 0]

    # Precompute smooth pitch transition penalty matrix (P x P)
    idx_grid = np.arange(n_melody_bins, dtype=np.float32)
    semi_dist = np.abs(idx_grid[:, None] - idx_grid[None, :]) / np.float32(bins_per_semitone)
    # Small steps (0-4 st) almost free; large leaps penalized; >15 st strongly penalized
    trans_pen = (
        np.float32(0.035) * np.minimum(semi_dist, np.float32(5.0))
        + np.float32(0.075) * np.maximum(np.float32(0.0), semi_dist - np.float32(5.0))
    ).astype(np.float32)
    trans_pen[semi_dist > (max_jump_bins / bins_per_semitone)] += np.float32(1.2)

    for t in range(1, n_frames):
        # scores[prev, curr] = dp[prev, t-1] - trans_pen[prev, curr]
        scores = dp[:, t - 1 : t] - trans_pen
        best_prev = np.argmax(scores, axis=0)
        dp[:, t] = scores[best_prev, np.arange(n_melody_bins)] + sal_norm[:, t]
        ptr[:, t] = best_prev.astype(np.int16)

    # Backtrack optimal smooth pitch path
    path_bins = np.empty(n_frames, dtype=np.int32)
    path_bins[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_frames - 2, -1, -1):
        path_bins[t] = int(ptr[path_bins[t + 1], t + 1])

    # Parabolic sub-bin interpolation around each chosen bin for ~10-cent accuracy
    pitch_midi = np.empty(n_frames, dtype=np.float32)
    voicing = np.zeros(n_frames, dtype=np.float32)

    for t in range(n_frames):
        b = int(path_bins[t])
        offset = 0.0
        if 1 <= b < n_melody_bins - 1:
            s0 = float(salience[b - 1, t])
            s1 = float(salience[b, t])
            s2 = float(salience[b + 1, t])
            denom = s0 - 2.0 * s1 + s2
            if abs(denom) > 1e-8 and s1 >= s0 and s1 >= s2:
                offset = float(np.clip(0.5 * (s0 - s2) / denom, -0.5, 0.5))

        energy_ok = float(rms[t]) >= 0.05 * rms_ref and float(rms[t]) >= 1e-4
        prom = float(prominence[t])
        local_rel = float(sal_norm[b, t])

        if energy_ok and prom >= 0.45 and local_rel >= 0.35:
            pitch_midi[t] = np.float32(fmin_midi + (b + offset) / bins_per_semitone)
            conf = min(1.0, (prom / 2.2) * local_rel)
            voicing[t] = np.float32(max(cfg.voicing_threshold + 0.05, conf))
        else:
            pitch_midi[t] = np.nan
            voicing[t] = 0.0

    return times, pitch_midi, voicing


def _extract_pyin(
    y: np.ndarray,
    sr: int,
    cfg: ExtractionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract f0 contour using librosa.pyin (ideal for solo vocals and mic QbH)."""
    import librosa

    hop_length = max(64, round(sr / cfg.contour_frame_rate_hz))
    frame_length = 2048
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=cfg.fmin_hz,
        fmax=cfg.fmax_hz,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
        fill_na=np.nan,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length).astype(np.float32)
    pitch_midi = hz_to_midi(f0)
    voicing = np.where(voiced_flag, voiced_probs, 0.0).astype(np.float32)
    return times, pitch_midi, voicing


def _extract_yin_fallback(
    y: np.ndarray,
    sr: int,
    cfg: ExtractionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact pure-NumPy/FFT YIN pitch tracker fallback (no external MIR deps)."""
    hop = max(64, round(sr / cfg.contour_frame_rate_hz))
    frame_len = 2048
    min_lag = max(2, int(sr / cfg.fmax_hz))
    max_lag = min(frame_len // 2, int(sr / cfg.fmin_hz))

    if len(y) < frame_len:
        y = np.pad(y, (0, frame_len - len(y)))

    num_frames = 1 + (len(y) - frame_len) // hop
    times = (np.arange(num_frames, dtype=np.float32) * hop + frame_len / 2.0) / float(sr)
    pitch_midi = np.full(num_frames, np.nan, dtype=np.float32)
    voicing = np.zeros(num_frames, dtype=np.float32)

    rms_global = float(np.sqrt(np.mean(y * y)) + 1e-8)
    threshold = 0.15

    for idx in range(num_frames):
        frame = y[idx * hop : idx * hop + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.04 * rms_global or rms < 1e-4:
            continue

        # Autocorrelation-based difference function via FFT
        w = frame_len // 2
        x = frame[:w]
        n_fft = 1 << int(np.ceil(np.log2(2 * frame_len)))
        f_frame = np.fft.rfft(frame, n=n_fft)
        f_x = np.fft.rfft(x, n=n_fft)
        acf = np.fft.irfft(f_frame * np.conj(f_x), n=n_fft)[: max_lag + 1]

        sq = frame * frame
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        e0 = csum[w]
        e_tau = csum[w : w + max_lag + 1] - csum[: max_lag + 1]
        d = np.maximum(0.0, e0 + e_tau - 2.0 * acf)

        # Cumulative mean normalized difference (CMND)
        cmnd = np.ones_like(d)
        running = np.cumsum(d[1:])
        denom = np.where(running > 1e-12, running, 1e-12)
        cmnd[1:] = d[1:] * np.arange(1, len(d)) / denom

        sub = cmnd[min_lag : max_lag + 1]
        below = np.flatnonzero(sub < threshold)
        if below.size > 0:
            k = int(below[0])
            while k + 1 < len(sub) and sub[k + 1] < sub[k]:
                k += 1
            tau = min_lag + k
        else:
            tau = min_lag + int(np.argmin(sub))

        min_val = float(cmnd[tau])
        if min_val < 0.35:
            if 1 <= tau < len(cmnd) - 1:
                s0, s1, s2 = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
                denom_p = s0 - 2.0 * s1 + s2
                shift = 0.5 * (s0 - s2) / denom_p if abs(denom_p) > 1e-9 else 0.0
                tau_refined = tau + float(np.clip(shift, -0.5, 0.5))
            else:
                tau_refined = float(tau)
            f0 = sr / tau_refined
            pitch_midi[idx] = np.float32(69.0 + 12.0 * np.log2(f0 / 440.0))
            voicing[idx] = np.float32(np.clip(1.0 - min_val, 0.0, 1.0))

    return times, pitch_midi, voicing


def _try_extract_basic_pitch(
    y: np.ndarray,
    sr: int,
    *,
    track_id: str,
    cfg: ExtractionConfig,
    source_type: str,
) -> MelodySequence | None:
    """Use Spotify's basic-pitch ONNX model if installed, then apply skyline filtering."""
    try:
        import soundfile as sf
        from basic_pitch.inference import predict
    except ImportError:
        return None

    with tempfile.TemporaryDirectory(prefix="melody_bp_") as tmp_dir:
        wav_path = Path(tmp_dir) / "input.wav"
        sf.write(str(wav_path), y, sr)
        _, _, note_events = predict(str(wav_path))

    notes = [
        NoteEvent(
            onset=float(start),
            offset=float(end),
            pitch_midi=float(pitch),
            confidence=float(amp),
        )
        for start, end, pitch, amp, _ in note_events
        if float(end) - float(start) >= cfg.min_note_duration_sec
    ]
    duration = float(len(y) / sr)
    seq = notes_to_melody_sequence(
        notes,
        track_id=track_id,
        frame_rate_hz=cfg.contour_frame_rate_hz,
        duration=duration,
        source_type=source_type,
        skyline=True,
    )
    clean_p, clean_v = clean_pitch_contour(
        seq.pitch_midi,
        seq.voicing,
        frame_rate_hz=cfg.contour_frame_rate_hz,
        config=cfg,
    )
    seq.pitch_midi = clean_p
    seq.voicing = clean_v
    return seq


def _resample_contour_to_grid(
    times: np.ndarray,
    pitch: np.ndarray,
    voicing: np.ndarray,
    *,
    duration: float,
    frame_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Snap an arbitrary-hop pitch contour onto an exact uniform frame_rate_hz grid."""
    num_frames = int(np.ceil(duration * frame_rate_hz)) + 1
    grid_times = np.arange(num_frames, dtype=np.float32) / np.float32(frame_rate_hz)

    if len(times) == 0:
        return (
            grid_times,
            np.full(num_frames, np.nan, dtype=np.float32),
            np.zeros(num_frames, dtype=np.float32),
        )

    idx = np.searchsorted(times, grid_times)
    idx = np.clip(idx, 0, len(times) - 1)
    left = np.maximum(0, idx - 1)
    choose_left = np.abs(grid_times - times[left]) < np.abs(grid_times - times[idx])
    nearest = np.where(choose_left, left, idx)

    return (
        grid_times,
        pitch[nearest].astype(np.float32),
        voicing[nearest].astype(np.float32),
    )
