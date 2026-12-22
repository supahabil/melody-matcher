"""Key- and tempo-invariant sliding-window pitch contour encoder.

Key invariance:
    Every window's pitch contour is mean-centered (`p - mean(p)`), eliminating any
    constant semitone transposition and handling slow vocal pitch drift.

Tempo invariance:
    Corpus tracks are indexed at `tempo_scale = 1.0` with window span `W`.
    At query time, the query contour is sampled across a geometric ladder of
    `tempo_scale` values `s` using span `W / s`, resampled to `D` points.
    If the query is `s` times faster than the indexed track, a `W / s` query span
    aligns 1-to-1 with a `W` reference span, and matching window offsets obey:
        match_start - s * query_start ≈ constant.
"""

from __future__ import annotations

import numpy as np

from melody_matcher.config import RepresentationConfig
from melody_matcher.models import ContourWindow, MelodySequence


def encode_contour_segment(
    times: np.ndarray,
    pitch_midi: np.ndarray,
    *,
    start_sec: float,
    end_sec: float,
    vector_dim: int = 32,
    min_voiced_ratio: float = 0.45,
    min_pitch_std: float = 0.25,
) -> tuple[np.ndarray, float] | None:
    """Encode a time segment `[start_sec, end_sec]` into an L2-normalized key-invariant vector.

    Returns `(vector, mean_pitch_midi)` or `None` if the segment is mostly unvoiced or flat.
    """
    if len(times) == 0 or end_sec <= start_sec:
        return None

    mask = (times >= start_sec - 1e-6) & (times <= end_sec + 1e-6)
    seg_times = times[mask]
    seg_pitch = pitch_midi[mask]
    if seg_times.size < 4:
        return None

    voiced = np.isfinite(seg_pitch)
    voiced_ratio = float(np.mean(voiced))
    if voiced_ratio < min_voiced_ratio:
        return None

    v_times = seg_times[voiced]
    v_pitch = seg_pitch[voiced]
    if v_pitch.size < 3:
        return None

    if float(np.std(v_pitch)) < min_pitch_std:
        return None

    # Resample smoothly onto `vector_dim` evenly spaced points across [start_sec, end_sec]
    target_times = np.linspace(start_sec, end_sec, vector_dim, dtype=np.float32)
    sampled = np.interp(target_times, v_times, v_pitch).astype(np.float32)

    mean_pitch = float(np.mean(sampled))
    centered = sampled - np.float32(mean_pitch)
    norm = float(np.linalg.norm(centered))
    if norm < 1e-6:
        return None

    vec = (centered / np.float32(norm)).astype(np.float32)
    return vec, mean_pitch


def extract_contour_windows(
    seq: MelodySequence,
    *,
    config: RepresentationConfig | None = None,
    hop_sec: float | None = None,
    tempo_scale: float = 1.0,
) -> list[ContourWindow]:
    """Extract overlapping key-invariant contour windows from a MelodySequence.

    Args:
        seq: Input MelodySequence.
        config: RepresentationConfig controlling window size and vector dimensionality.
        hop_sec: Window stride in seconds (defaults to `config.index_hop_sec`).
        tempo_scale: Assumed `query_speed / reference_speed`. A scale of `1.15`
            extracts windows of duration `window_sec / 1.15` so a query played 15%
            faster matches corpus windows indexed at `tempo_scale = 1.0`.
    """
    cfg = config or RepresentationConfig()
    if seq.num_frames == 0 or tempo_scale <= 0.0:
        return []

    raw_window_sec = cfg.window_sec / float(tempo_scale)
    stride_sec = (hop_sec if hop_sec is not None else cfg.index_hop_sec) / float(tempo_scale)
    stride_sec = max(0.10, stride_sec)

    t_min = float(seq.times[0])
    t_max = float(seq.times[-1])
    total_span = t_max - t_min

    windows: list[ContourWindow] = []

    if total_span + 1e-4 < raw_window_sec:
        # Allow a single fallback window if the query is slightly shorter than the window
        if total_span >= 0.65 * raw_window_sec:
            encoded = encode_contour_segment(
                seq.times,
                seq.pitch_midi,
                start_sec=t_min,
                end_sec=t_max,
                vector_dim=cfg.vector_dim,
                min_voiced_ratio=cfg.min_voiced_ratio,
                min_pitch_std=cfg.min_pitch_std_semitones,
            )
            if encoded is not None:
                vec, mean_p = encoded
                windows.append(
                    ContourWindow(
                        track_id=seq.track_id,
                        start_sec=t_min,
                        end_sec=t_max,
                        mean_pitch_midi=mean_p,
                        vector=vec,
                    )
                )
        return windows

    starts = np.arange(t_min, t_max - raw_window_sec + 1e-4, stride_sec, dtype=np.float64)
    # Ensure the trailing edge of the phrase is covered
    last_possible = t_max - raw_window_sec
    if len(starts) == 0 or (last_possible - starts[-1]) > 0.35 * stride_sec:
        starts = np.append(starts, max(t_min, last_possible))

    for s in starts:
        start_f = float(s)
        end_f = start_f + raw_window_sec
        encoded = encode_contour_segment(
            seq.times,
            seq.pitch_midi,
            start_sec=start_f,
            end_sec=end_f,
            vector_dim=cfg.vector_dim,
            min_voiced_ratio=cfg.min_voiced_ratio,
            min_pitch_std=cfg.min_pitch_std_semitones,
        )
        if encoded is None:
            continue
        vec, mean_p = encoded
        windows.append(
            ContourWindow(
                track_id=seq.track_id,
                start_sec=start_f,
                end_sec=end_f,
                mean_pitch_midi=mean_p,
                vector=vec,
            )
        )

    return windows


def extract_multiscale_query_windows(
    seq: MelodySequence,
    *,
    config: RepresentationConfig | None = None,
) -> list[tuple[float, list[ContourWindow]]]:
    """Extract query contour windows across the entire tempo-scale ladder."""
    cfg = config or RepresentationConfig()
    results: list[tuple[float, list[ContourWindow]]] = []
    for scale in cfg.tempo_scales:
        wins = extract_contour_windows(
            seq,
            config=cfg,
            hop_sec=cfg.query_hop_sec,
            tempo_scale=scale,
        )
        if wins:
            results.append((float(scale), wins))
    return results
