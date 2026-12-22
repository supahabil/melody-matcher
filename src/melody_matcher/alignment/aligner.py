"""Stage B: Fast NumPy-vectorized Subsequence DTW and Local Smith-Waterman alignment."""

from __future__ import annotations

import numpy as np

from melody_matcher.config import AlignmentConfig
from melody_matcher.models import AlignmentMode, AlignmentPath, MelodySequence


def estimate_key_offset(
    query: MelodySequence,
    target: MelodySequence,
    *,
    bin_width: float = 0.5,
    max_samples: int = 250,
    top_n: int = 2,
) -> list[float]:
    """Estimate dominant key transpositions (`query_pitch - target_pitch`) via pitch histogram."""
    q_v = query.pitch_midi[query.voiced_mask]
    r_v = target.pitch_midi[target.voiced_mask]
    if q_v.size == 0 or r_v.size == 0:
        return [0.0]

    if q_v.size > max_samples:
        q_v = q_v[np.linspace(0, q_v.size - 1, max_samples, dtype=int)]
    if r_v.size > max_samples:
        r_v = r_v[np.linspace(0, r_v.size - 1, max_samples, dtype=int)]

    diffs = (q_v[:, None] - r_v[None, :]).ravel()
    lo = float(np.floor(np.min(diffs))) - bin_width
    hi = float(np.ceil(np.max(diffs))) + bin_width
    if hi <= lo:
        return [float(np.median(diffs))]

    bins = np.arange(lo, hi + bin_width, bin_width)
    counts, edges = np.histogram(diffs, bins=bins)
    if counts.size == 0:
        return [float(np.median(diffs))]

    # Pick distinct peaks separated by at least 1.5 semitones
    order = np.argsort(-counts)
    peaks: list[float] = []
    for idx in order:
        center = float(0.5 * (edges[idx] + edges[idx + 1]))
        if all(abs(center - p) >= 1.5 for p in peaks):
            peaks.append(center)
            if len(peaks) >= top_n:
                break
    return peaks or [0.0]


def align_melodies(
    query: MelodySequence,
    target: MelodySequence,
    *,
    mode: AlignmentMode = AlignmentMode.AUTO,
    initial_key_offset: float | None = None,
    config: AlignmentConfig | None = None,
) -> AlignmentPath | None:
    """Align `query` against `target` using Subsequence DTW or Local Smith-Waterman.

    In `AUTO` mode, short queries (`<= short_query_threshold_sec`) use Subsequence DTW
    when the target is at least as long as the query; longer full-song queries use
    Local Smith-Waterman to locate shared internal motifs in both tracks.
    """
    cfg = config or AlignmentConfig()
    if query.num_frames < 4 or target.num_frames < 4:
        return None
    if not np.any(query.voiced_mask) or not np.any(target.voiced_mask):
        return None

    chosen = mode
    if chosen == AlignmentMode.AUTO:
        q_voiced_span = _voiced_span_sec(query)
        if q_voiced_span <= cfg.short_query_threshold_sec:
            chosen = AlignmentMode.SUBSEQUENCE_DTW
        else:
            chosen = AlignmentMode.LOCAL_SMITH_WATERMAN

    key_candidates = (
        [float(initial_key_offset)]
        if initial_key_offset is not None
        else estimate_key_offset(query, target, top_n=2)
    )

    best_path: AlignmentPath | None = None
    for k_init in key_candidates:
        if chosen == AlignmentMode.SUBSEQUENCE_DTW:
            path = align_subsequence_dtw(query, target, key_offset=k_init, config=cfg)
        else:
            path = align_local_smith_waterman(query, target, key_offset=k_init, config=cfg)

        if path is None:
            continue

        # Single refinement pass if the aligned path reveals a slightly sharper key offset
        if abs(path.key_offset_semitones - k_init) >= 0.30:
            refined = (
                align_subsequence_dtw(
                    query, target, key_offset=path.key_offset_semitones, config=cfg
                )
                if chosen == AlignmentMode.SUBSEQUENCE_DTW
                else align_local_smith_waterman(
                    query, target, key_offset=path.key_offset_semitones, config=cfg
                )
            )
            if refined is not None and refined.pitch_mae_semitones <= path.pitch_mae_semitones + 0.05:
                path = refined

        if best_path is None or _is_better_path(path, best_path):
            best_path = path

    return best_path


def align_subsequence_dtw(
    query: MelodySequence,
    target: MelodySequence,
    *,
    key_offset: float,
    config: AlignmentConfig | None = None,
) -> AlignmentPath | None:
    """Align the voiced span of `query` to the optimal subsequence of `target`.

    Uses unbiased step transitions {(1, 1), (1, 2), (2, 1)} so tempo ratios in
    [0.5x, 2.0x] incur no length bias, and runs row-vectorized in NumPy.
    """
    cfg = config or AlignmentConfig()

    # Trim leading/trailing unvoiced silence from the query while keeping exact index mapping
    voiced_indices = np.flatnonzero(query.voiced_mask)
    if voiced_indices.size < 4:
        return None
    q_trim_start = int(voiced_indices[0])
    q_trim_end = int(voiced_indices[-1]) + 1

    q_p = query.pitch_midi[q_trim_start:q_trim_end]
    q_v = query.voiced_mask[q_trim_start:q_trim_end]
    r_p = target.pitch_midi
    r_v = target.voiced_mask

    n = len(q_p)
    m = len(r_p)
    if n < 3 or m < 3:
        return None

    cost = _build_cost_matrix(q_p, q_v, r_p, r_v, key_offset=key_offset, cfg=cfg)

    inf = np.float32(1e12)
    dp = np.full((n, m), inf, dtype=np.float32)
    # Backpointer codes: 0 = start, 1 = (i-1, j-1), 2 = (i-1, j-2), 3 = (i-2, j-1)
    ptr = np.zeros((n, m), dtype=np.uint8)

    # Free start anywhere along the reference sequence
    dp[0, :] = cost[0, :]

    if n > 1:
        # Row 1 can come from (0, j-1) or (0, j-2)
        c1 = dp[0, :-1] + cost[1, 1:]
        dp[1, 1:] = c1
        ptr[1, 1:] = 1

        if m > 2:
            c2 = dp[0, :-2] + np.float32(0.5) * (cost[1, 1:-1] + cost[1, 2:]) + np.float32(0.02)
            better2 = c2 < dp[1, 2:]
            dp[1, 2:] = np.where(better2, c2, dp[1, 2:])
            ptr[1, 2:] = np.where(better2, 2, ptr[1, 2:])

    for i in range(2, n):
        # Step (1, 1): from (i-1, j-1)
        c11 = dp[i - 1, :-1] + cost[i, 1:]
        best = c11.copy()
        bp = np.ones(m - 1, dtype=np.uint8)

        # Step (2, 1): from (i-2, j-1), covers both query frames i-1 and i
        c21 = dp[i - 2, :-1] + cost[i - 1, 1:] + cost[i, 1:] + np.float32(0.02)
        mask21 = c21 < best
        best = np.where(mask21, c21, best)
        bp = np.where(mask21, 3, bp)

        # Step (1, 2): from (i-1, j-2), covers reference frames j-1 and j
        if m > 2:
            c12 = (
                dp[i - 1, :-2]
                + np.float32(0.5) * (cost[i, 1:-1] + cost[i, 2:])
                + np.float32(0.02)
            )
            mask12 = c12 < best[1:]
            best[1:] = np.where(mask12, c12, best[1:])
            bp[1:] = np.where(mask12, 2, bp[1:])

        dp[i, 1:] = best
        ptr[i, 1:] = bp

    # Free end anywhere along the reference sequence
    end_j = int(np.argmin(dp[n - 1, :]))
    if not np.isfinite(dp[n - 1, end_j]) or dp[n - 1, end_j] >= inf * 0.5:
        return None

    # Traceback
    q_path: list[int] = []
    m_path: list[int] = []
    i, j = n - 1, end_j
    while i >= 0 and j >= 0:
        q_path.append(i + q_trim_start)
        m_path.append(j)
        code = int(ptr[i, j])
        if i == 0 or code == 0:
            break
        if code == 1:
            i -= 1
            j -= 1
        elif code == 2:
            i -= 1
            j -= 2
        elif code == 3:
            # Record intermediate query frame for accurate pitch statistics
            q_path.append(i - 1 + q_trim_start)
            m_path.append(j)
            i -= 2
            j -= 1
        else:
            break

    q_path.reverse()
    m_path.reverse()
    return _finalize_alignment_path(
        query=query,
        target=target,
        q_indices=np.array(q_path, dtype=np.int32),
        m_indices=np.array(m_path, dtype=np.int32),
        raw_score=float(-dp[n - 1, end_j] / max(1, n)),
        mode=AlignmentMode.SUBSEQUENCE_DTW,
    )


def align_local_smith_waterman(
    query: MelodySequence,
    target: MelodySequence,
    *,
    key_offset: float,
    config: AlignmentConfig | None = None,
) -> AlignmentPath | None:
    """Find the highest-scoring shared local melodic motif inside both tracks.

    Uses local Smith-Waterman with tempo-flexible transitions {(1, 1), (1, 2), (2, 1)}
    and row-vectorized NumPy DP.
    """
    cfg = config or AlignmentConfig()
    q_p = query.pitch_midi
    q_v = query.voiced_mask
    r_p = target.pitch_midi
    r_v = target.voiced_mask

    n = len(q_p)
    m = len(r_p)
    if n < 4 or m < 4:
        return None

    sim = _build_similarity_matrix(q_p, q_v, r_p, r_v, key_offset=key_offset, cfg=cfg)

    h = np.zeros((n, m), dtype=np.float32)
    # Backpointer: 0 = stop/restart, 1 = (i-1, j-1), 2 = (i-1, j-2), 3 = (i-2, j-1)
    ptr = np.zeros((n, m), dtype=np.uint8)

    h[0, :] = np.maximum(np.float32(0.0), sim[0, :])
    if n > 1:
        s11 = h[0, :-1] + sim[1, 1:]
        pos = s11 > 0.0
        h[1, 1:] = np.where(pos, s11, 0.0)
        ptr[1, 1:] = np.where(pos, 1, 0)

    step_w = np.float32(0.70)  # 0.70*2 = 1.40 -> (1,2)+(2,1)=2.80 < 3*(1,1)=3.00 (no zig-zag bias)

    for i in range(2, n):
        s11 = h[i - 1, :-1] + sim[i, 1:]
        best = np.maximum(np.float32(0.0), s11)
        bp = np.where(s11 > 0.0, np.uint8(1), np.uint8(0))

        s21 = h[i - 2, :-1] + step_w * (sim[i - 1, 1:] + sim[i, 1:])
        mask21 = s21 > best
        best = np.where(mask21, s21, best)
        bp = np.where(mask21, np.uint8(3), bp)

        if m > 2:
            s12 = h[i - 1, :-2] + step_w * (sim[i, 1:-1] + sim[i, 2:])
            mask12 = s12 > best[1:]
            best[1:] = np.where(mask12, s12, best[1:])
            bp[1:] = np.where(mask12, np.uint8(2), bp[1:])

        h[i, 1:] = best
        ptr[i, 1:] = bp

    flat_best = int(np.argmax(h))
    end_i, end_j = divmod(flat_best, m)
    max_score = float(h[end_i, end_j])
    if max_score < cfg.sw_min_score:
        return None

    # Traceback until score reaches 0
    q_path: list[int] = []
    m_path: list[int] = []
    i, j = end_i, end_j
    while i >= 0 and j >= 0 and h[i, j] > 0.0:
        q_path.append(i)
        m_path.append(j)
        code = int(ptr[i, j])
        if code == 0:
            break
        if code == 1:
            i -= 1
            j -= 1
        elif code == 2:
            i -= 1
            j -= 2
        elif code == 3:
            q_path.append(i - 1)
            m_path.append(j)
            i -= 2
            j -= 1
        else:
            break

    if len(q_path) < 4:
        return None

    q_path.reverse()
    m_path.reverse()

    # Trim any unvoiced frames at the exact endpoints of the local alignment
    q_arr = np.array(q_path, dtype=np.int32)
    m_arr = np.array(m_path, dtype=np.int32)
    both_v = query.voiced_mask[q_arr] & target.voiced_mask[m_arr]
    if np.any(both_v):
        v_pos = np.flatnonzero(both_v)
        q_arr = q_arr[v_pos[0] : v_pos[-1] + 1]
        m_arr = m_arr[v_pos[0] : v_pos[-1] + 1]

    return _finalize_alignment_path(
        query=query,
        target=target,
        q_indices=q_arr,
        m_indices=m_arr,
        raw_score=max_score,
        mode=AlignmentMode.LOCAL_SMITH_WATERMAN,
    )


def _octave_aware_pitch_diff(diff: np.ndarray, *, octave_penalty: float = 0.65) -> np.ndarray:
    """Compute pitch error softening exact +/-12 st octave flips (common in polyphonic mixes/QbH)."""
    d1 = np.abs(diff - np.float32(12.0)) + np.float32(octave_penalty)
    d2 = np.abs(diff - np.float32(24.0)) + np.float32(2.0 * octave_penalty)
    return np.minimum(diff, np.minimum(d1, d2))


def _build_cost_matrix(
    q_p: np.ndarray,
    q_v: np.ndarray,
    r_p: np.ndarray,
    r_v: np.ndarray,
    *,
    key_offset: float,
    cfg: AlignmentConfig,
) -> np.ndarray:
    """Compute frame-wise pitch cost matrix for Subsequence DTW."""
    both_voiced = q_v[:, None] & r_v[None, :]
    both_unvoiced = (~q_v[:, None]) & (~r_v[None, :])

    q_safe = np.where(q_v, q_p - np.float32(key_offset), np.float32(0.0))
    r_safe = np.where(r_v, r_p, np.float32(0.0))
    diff = _octave_aware_pitch_diff(np.abs(q_safe[:, None] - r_safe[None, :]))
    voiced_cost = np.minimum(diff, np.float32(cfg.max_frame_pitch_error))

    cost = np.full((len(q_p), len(r_p)), np.float32(cfg.unvoiced_mismatch_cost), dtype=np.float32)
    cost = np.where(both_unvoiced, np.float32(cfg.both_unvoiced_cost), cost)
    cost = np.where(both_voiced, voiced_cost, cost)
    return cost


def _build_similarity_matrix(
    q_p: np.ndarray,
    q_v: np.ndarray,
    r_p: np.ndarray,
    r_v: np.ndarray,
    *,
    key_offset: float,
    cfg: AlignmentConfig,
) -> np.ndarray:
    """Compute frame-wise signed similarity matrix for Local Smith-Waterman."""
    both_voiced = q_v[:, None] & r_v[None, :]
    both_unvoiced = (~q_v[:, None]) & (~r_v[None, :])

    q_safe = np.where(q_v, q_p - np.float32(key_offset), np.float32(0.0))
    r_safe = np.where(r_v, r_p, np.float32(0.0))
    diff = _octave_aware_pitch_diff(np.abs(q_safe[:, None] - r_safe[None, :]))

    tol = np.float32(max(0.25, cfg.pitch_tolerance_semitones))
    voiced_sim = np.clip(np.float32(1.0) - diff / tol, np.float32(-1.5), np.float32(1.0))

    sim = np.full(
        (len(q_p), len(r_p)), np.float32(cfg.sw_unvoiced_mismatch_penalty), dtype=np.float32
    )
    sim = np.where(both_unvoiced, np.float32(cfg.sw_both_unvoiced_reward), sim)
    sim = np.where(both_voiced, voiced_sim, sim)
    return sim


def _finalize_alignment_path(
    *,
    query: MelodySequence,
    target: MelodySequence,
    q_indices: np.ndarray,
    m_indices: np.ndarray,
    raw_score: float,
    mode: AlignmentMode,
) -> AlignmentPath | None:
    """Compute exact timestamps, refined key offset, tempo ratio, MAE, and linearity."""
    if len(q_indices) < 3:
        return None

    qt = query.times[q_indices].astype(np.float64)
    rt = target.times[m_indices].astype(np.float64)
    qp = query.pitch_midi[q_indices]
    rp = target.pitch_midi[m_indices]
    qv = query.voiced_mask[q_indices]
    rv = target.voiced_mask[m_indices]

    both_voiced = qv & rv
    if int(np.sum(both_voiced)) < 3:
        return None

    key_offset = float(np.median(qp[both_voiced] - rp[both_voiced]))
    pitch_errors = _octave_aware_pitch_diff(np.abs((qp[both_voiced] - key_offset) - rp[both_voiced]))
    pitch_mae = float(np.mean(pitch_errors))
    matched_pitch_std = float(np.std(rp[both_voiced]))

    # Voiced overlap: fraction of aligned path where BOTH tracks actually carry melody
    # (prevents unvoiced silence matching silence from inflating confidence)
    either_voiced = qv | rv
    voiced_overlap = float(np.sum(both_voiced) / max(1, int(np.sum(either_voiced))))
    frame_step = 1.0 / max(1.0, query.frame_rate_hz)
    matched_voiced_dur = float(int(np.sum(both_voiced)) * frame_step)

    # Robust linear regression slope of match_time vs query_time -> match_span / query_span
    q_var = float(np.var(qt))
    r_var = float(np.var(rt))
    if q_var > 1e-6 and r_var > 1e-6:
        cov = float(np.mean((qt - np.mean(qt)) * (rt - np.mean(rt))))
        tempo_ratio = float(cov / q_var)
        corr = cov / float(np.sqrt(q_var * r_var))
        linearity = float(np.clip(corr * corr, 0.0, 1.0))
    else:
        q_span = max(1e-6, float(qt[-1] - qt[0]))
        r_span = max(1e-6, float(rt[-1] - rt[0]))
        tempo_ratio = r_span / q_span
        linearity = 0.0

    # Add one frame step to the end timestamp so inclusive spans match true note durations
    q_dt = 1.0 / max(1.0, query.frame_rate_hz)
    r_dt = 1.0 / max(1.0, target.frame_rate_hz)

    return AlignmentPath(
        query_indices=q_indices,
        match_indices=m_indices,
        query_start_sec=float(qt[0]),
        query_end_sec=min(float(query.times[-1]) + q_dt, float(qt[-1]) + q_dt),
        match_start_sec=float(rt[0]),
        match_end_sec=min(float(target.times[-1]) + r_dt, float(rt[-1]) + r_dt),
        key_offset_semitones=key_offset,
        tempo_ratio=tempo_ratio,
        pitch_mae_semitones=pitch_mae,
        path_linearity=linearity,
        voiced_agreement=voiced_overlap,
        matched_voiced_duration_sec=matched_voiced_dur,
        matched_pitch_std_semitones=matched_pitch_std,
        raw_score=raw_score,
        mode=mode,
    )


def _voiced_span_sec(seq: MelodySequence) -> float:
    idx = np.flatnonzero(seq.voiced_mask)
    if idx.size == 0:
        return 0.0
    return float(seq.times[idx[-1]] - seq.times[idx[0]])


def _is_better_path(a: AlignmentPath, b: AlignmentPath) -> bool:
    if a.mode == AlignmentMode.LOCAL_SMITH_WATERMAN:
        return a.raw_score > b.raw_score
    return a.pitch_mae_semitones < b.pitch_mae_semitones
