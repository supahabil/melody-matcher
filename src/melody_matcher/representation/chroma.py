"""Zero-mean sharpened CQT chroma extraction and 12-shift FAISS window encoding.

Complements monophonic pitch-contour matching on full-mix polyphonic songs
(distorted guitar riffs, basslines down to C1 = 32.7 Hz, and harmonic hooks).
"""

from __future__ import annotations

import numpy as np

from melody_matcher.config import ExtractionConfig, RepresentationConfig
from melody_matcher.models import ChromaWindow, MelodySequence


def extract_sharpened_chroma(
    y_harmonic: np.ndarray,
    sample_rate: int,
    *,
    config: ExtractionConfig | None = None,
    time_offset_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute 10 Hz zero-mean L2-normalized sharpened CQT chroma from harmonic audio.

    Spans C1 (32.7 Hz) to C6 (1046.5 Hz) so both deep bass riffs (e.g., Under Pressure)
    and upper guitar/vocal melodies are captured cleanly.
    """
    cfg = config or ExtractionConfig()
    y = np.asarray(y_harmonic, dtype=np.float32)
    if y.size == 0 or sample_rate <= 0:
        return None

    try:
        import librosa
    except ImportError:
        return None

    hop_length = max(64, round(sample_rate / cfg.chroma_frame_rate_hz))
    raw = librosa.feature.chroma_cqt(
        y=y,
        sr=sample_rate,
        hop_length=hop_length,
        fmin=cfg.chroma_fmin_hz,
        n_octaves=5,
        bins_per_octave=36,
        norm=None,
    ).astype(np.float32)

    if raw.shape[1] == 0:
        return None

    # Sharpen spectral peaks and zero-mean normalize per frame so unrelated chords stay ~orthogonal
    sharp = np.power(np.maximum(raw, np.float32(0.0)), np.float32(cfg.chroma_sharpen_power))
    centered = sharp - np.mean(sharp, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True)
    chroma = np.where(norms > 1e-6, centered / np.maximum(norms, np.float32(1e-6)), np.float32(0.0))

    times = librosa.times_like(chroma, sr=sample_rate, hop_length=hop_length).astype(np.float32)
    if time_offset_sec != 0.0:
        times = times + np.float32(time_offset_sec)

    return chroma.astype(np.float32), times


def _encode_chroma_matrix(
    chroma: np.ndarray,
    times: np.ndarray,
    *,
    start_sec: float,
    end_sec: float,
    num_frames: int = 8,
    min_temporal_std: float = 0.12,
) -> np.ndarray | None:
    """Resample chroma over [start_sec, end_sec] into a (12, num_frames) matrix."""
    if chroma.shape[1] < 3 or end_sec <= start_sec:
        return None

    mask = (times >= start_sec - 1e-6) & (times <= end_sec + 1e-6)
    seg_t = times[mask]
    seg_c = chroma[:, mask]
    if seg_t.size < 3:
        return None

    # Reject static single-chord fadeouts / silence (near-zero temporal variation)
    active = np.linalg.norm(seg_c, axis=0) > 1e-4
    if float(np.mean(active)) < 0.45:
        return None
    temporal_std = float(np.mean(np.std(seg_c[:, active], axis=1)))
    if temporal_std < min_temporal_std:
        return None

    target_t = np.linspace(start_sec, end_sec, num_frames, dtype=np.float32)
    resampled = np.empty((12, num_frames), dtype=np.float32)
    for pitch_cls in range(12):
        resampled[pitch_cls, :] = np.interp(target_t, seg_t, seg_c[pitch_cls, :]).astype(np.float32)

    # Zero-mean each resampled frame and L2-normalize the full (12, num_frames) block
    resampled -= np.mean(resampled, axis=0, keepdims=True)
    norm = float(np.linalg.norm(resampled))
    if norm < 1e-6:
        return None
    return (resampled / np.float32(norm)).astype(np.float32)


def extract_chroma_windows(
    seq: MelodySequence,
    *,
    config: RepresentationConfig | None = None,
    hop_sec: float | None = None,
    tempo_scale: float = 1.0,
) -> list[ChromaWindow]:
    """Extract overlapping flattened 96D chroma windows at `tempo_scale`."""
    cfg = config or RepresentationConfig()
    if seq.chroma is None or seq.chroma_times is None or seq.chroma.shape[1] < 4 or tempo_scale <= 0:
        return []

    raw_window = cfg.chroma_window_sec / float(tempo_scale)
    stride = (hop_sec if hop_sec is not None else cfg.chroma_index_hop_sec) / float(tempo_scale)
    stride = max(0.15, stride)

    t_min = float(seq.chroma_times[0])
    t_max = float(seq.chroma_times[-1])
    total_span = t_max - t_min

    windows: list[ChromaWindow] = []
    if total_span + 1e-4 < raw_window:
        if total_span >= 0.65 * raw_window:
            mat = _encode_chroma_matrix(
                seq.chroma,
                seq.chroma_times,
                start_sec=t_min,
                end_sec=t_max,
                num_frames=cfg.chroma_window_frames,
                min_temporal_std=cfg.min_chroma_temporal_std,
            )
            if mat is not None:
                windows.append(
                    ChromaWindow(
                        track_id=seq.track_id,
                        start_sec=t_min,
                        end_sec=t_max,
                        vector=mat.reshape(-1),
                    )
                )
        return windows

    starts = np.arange(t_min, t_max - raw_window + 1e-4, stride, dtype=np.float64)
    last_possible = t_max - raw_window
    if len(starts) == 0 or (last_possible - starts[-1]) > 0.35 * stride:
        starts = np.append(starts, max(t_min, last_possible))

    for s in starts:
        s_f = float(s)
        e_f = s_f + raw_window
        mat = _encode_chroma_matrix(
            seq.chroma,
            seq.chroma_times,
            start_sec=s_f,
            end_sec=e_f,
            num_frames=cfg.chroma_window_frames,
            min_temporal_std=cfg.min_chroma_temporal_std,
        )
        if mat is None:
            continue
        windows.append(
            ChromaWindow(
                track_id=seq.track_id,
                start_sec=s_f,
                end_sec=e_f,
                vector=mat.reshape(-1),
            )
        )

    return windows


def extract_multiscale_chroma_query_windows(
    seq: MelodySequence,
    *,
    config: RepresentationConfig | None = None,
) -> list[tuple[float, int, list[ChromaWindow]]]:
    """Extract query chroma windows across all tempo scales and all 12 circular pitch shifts.

    Returns tuples of `(tempo_scale, key_offset_semitones, shifted_windows)` where
    `key_offset_semitones` follows the engine convention `query_pitch - match_pitch` in `[-5, +6]`.
    """
    cfg = config or RepresentationConfig()
    if seq.chroma is None or seq.chroma_times is None or seq.chroma.shape[1] < 4:
        return []

    n_frames = cfg.chroma_window_frames
    batches: list[tuple[float, int, list[ChromaWindow]]] = []

    for scale in cfg.chroma_tempo_scales:
        base_windows = extract_chroma_windows(
            seq,
            config=cfg,
            hop_sec=cfg.chroma_query_hop_sec,
            tempo_scale=scale,
        )
        if not base_windows:
            continue

        # Generate all 12 circular semitone shifts from the unshifted base windows
        for roll_shift in range(12):
            signed_roll = roll_shift if roll_shift <= 6 else roll_shift - 12
            key_offset = -signed_roll  # query_pitch - match_pitch
            if roll_shift == 0:
                batches.append((float(scale), key_offset, base_windows))
                continue

            shifted: list[ChromaWindow] = []
            for w in base_windows:
                mat = w.vector.reshape(12, n_frames)
                rolled = np.roll(mat, roll_shift, axis=0).reshape(-1).astype(np.float32)
                shifted.append(
                    ChromaWindow(
                        track_id=w.track_id,
                        start_sec=w.start_sec,
                        end_sec=w.end_sec,
                        vector=rolled,
                    )
                )
            batches.append((float(scale), key_offset, shifted))

    return batches
