"""Stage A & Stage B harmonic/riff matching over 10 Hz zero-mean sharpened CQT chroma.

Complements contour-based matching on polyphonic mixes (distorted guitars, basslines
down to C1 = 32.7 Hz, and harmonic hooks) while keeping full key- and tempo-invariance.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from melody_matcher.config import AlignmentConfig, RepresentationConfig, RetrievalConfig
from melody_matcher.indexing.store import MelodyStore
from melody_matcher.indexing.vector_index import VectorIndex
from melody_matcher.models import AlignmentMode, CandidateRegion, ChromaWindow, MelodySequence
from melody_matcher.representation.chroma import extract_multiscale_chroma_query_windows


@dataclass(slots=True)
class ChromaAlignmentResult:
    """Result of Stage B chroma Subsequence DTW or Local Smith-Waterman alignment."""

    query_start_sec: float
    query_end_sec: float
    match_start_sec: float
    match_end_sec: float
    key_offset_semitones: float  # query_pitch - match_pitch in [-5, +6]
    tempo_ratio: float  # match_span / query_span (= query_speed / match_speed)
    mean_cosine: float
    path_linearity: float
    similarity_score: float  # calibrated [0.0, 1.0]
    mode: AlignmentMode


@dataclass(slots=True)
class _ChromaVote:
    q_start: float
    q_end: float
    t_start: float
    t_end: float
    offset: float
    cosine: float


def retrieve_chroma_candidates(
    query: MelodySequence,
    chroma_index: VectorIndex,
    store: MelodyStore,
    *,
    rep_config: RepresentationConfig | None = None,
    ret_config: RetrievalConfig | None = None,
    exclude_track_ids: set[str] | None = None,
) -> list[CandidateRegion]:
    """Retrieve coarse candidate regions across all 12 circular pitch shifts & tempo scales."""
    rep_cfg = rep_config or RepresentationConfig()
    ret_cfg = ret_config or RetrievalConfig()
    excluded = exclude_track_ids or set()

    if chroma_index.size == 0 or query.chroma is None:
        return []

    batches = extract_multiscale_chroma_query_windows(query, config=rep_cfg)
    if not batches:
        return []

    flat_meta: list[tuple[float, int, ChromaWindow]] = []
    flat_vecs: list[np.ndarray] = []
    for scale, key_offset, wins in batches:
        for w in wins:
            flat_meta.append((scale, key_offset, w))
            flat_vecs.append(w.vector)

    if not flat_vecs:
        return []

    query_mat = np.vstack(flat_vecs).astype(np.float32)
    scores, ids = chroma_index.search(query_mat, top_k=ret_cfg.chroma_top_k_per_window)

    valid_mask = (ids >= 0) & (scores >= ret_cfg.min_chroma_window_cosine)
    hit_ids = ids[valid_mask].tolist()
    if not hit_ids:
        return []

    win_lookup = store.get_chroma_windows_by_ids(hit_ids)

    grouped: dict[tuple[str, float, int], list[_ChromaVote]] = defaultdict(list)
    for row_idx, (scale, key_offset, q_win) in enumerate(flat_meta):
        for sim, vid in zip(scores[row_idx], ids[row_idx]):
            if vid < 0 or sim < ret_cfg.min_chroma_window_cosine:
                continue
            rec = win_lookup.get(int(vid))
            if rec is None or rec.track_id in excluded:
                continue
            offset = rec.start_sec - scale * q_win.start_sec
            grouped[(rec.track_id, scale, key_offset)].append(
                _ChromaVote(
                    q_start=q_win.start_sec,
                    q_end=q_win.end_sec,
                    t_start=rec.start_sec,
                    t_end=rec.end_sec,
                    offset=offset,
                    cosine=float(sim),
                )
            )

    if not grouped:
        return []

    raw: list[CandidateRegion] = []
    tol = float(ret_cfg.hough_offset_bin_sec)
    for (track_id, scale, key_offset), votes in grouped.items():
        votes.sort(key=lambda v: v.offset)
        clusters: list[list[_ChromaVote]] = []
        cur = [votes[0]]
        anchor = votes[0].offset
        for v in votes[1:]:
            if v.offset - anchor <= tol:
                cur.append(v)
            else:
                clusters.append(cur)
                cur = [v]
                anchor = v.offset
        clusters.append(cur)

        for cluster in clusters:
            best_by_q: dict[int, _ChromaVote] = {}
            for v in cluster:
                qk = round(v.q_start * 10.0)
                prev = best_by_q.get(qk)
                if prev is None or v.cosine > prev.cosine:
                    best_by_q[qk] = v
            dedup = list(best_by_q.values())
            vote_score = float(sum(v.cosine * v.cosine for v in dedup))
            raw.append(
                CandidateRegion(
                    track_id=track_id,
                    query_start_sec=min(v.q_start for v in dedup),
                    query_end_sec=max(v.q_end for v in dedup),
                    match_start_sec=min(v.t_start for v in dedup),
                    match_end_sec=max(v.t_end for v in dedup),
                    estimated_tempo_ratio=scale,
                    estimated_key_offset=float(key_offset),
                    vote_score=vote_score,
                    vote_count=len(dedup),
                )
            )

    raw.sort(key=lambda c: (c.vote_score, c.vote_count), reverse=True)
    kept: list[CandidateRegion] = []
    per_track: dict[str, int] = defaultdict(int)
    for cand in raw:
        if len(kept) >= ret_cfg.chroma_max_candidates:
            break
        if per_track[cand.track_id] >= ret_cfg.max_candidates_per_track:
            continue
        if _overlaps(cand, kept):
            continue
        kept.append(cand)
        per_track[cand.track_id] += 1
    return kept


def align_chroma_sequences(
    query: MelodySequence,
    target: MelodySequence,
    *,
    mode: AlignmentMode = AlignmentMode.SUBSEQUENCE_DTW,
    initial_key_offset: float | None = None,
    config: AlignmentConfig | None = None,
) -> ChromaAlignmentResult | None:
    """Align `query.chroma` against `target.chroma` using sDTW or Local Smith-Waterman."""
    cfg = config or AlignmentConfig()
    if (
        query.chroma is None
        or query.chroma_times is None
        or target.chroma is None
        or target.chroma_times is None
    ):
        return None
    if query.chroma.shape[1] < 5 or target.chroma.shape[1] < 5:
        return None

    # Build normalized [chroma, delta_weight * delta_chroma] features for rhythmic crispness
    q_feat = _augment_chroma_with_delta(query.chroma, weight=cfg.chroma_delta_weight)
    t_feat = _augment_chroma_with_delta(target.chroma, weight=cfg.chroma_delta_weight)

    if initial_key_offset is not None:
        # Test the candidate pitch class shift (plus +/- 0, exact mod 12)
        base_roll = (-round(initial_key_offset)) % 12
        shifts = [base_roll]
    else:
        shifts = list(range(12))

    best: ChromaAlignmentResult | None = None
    for roll_shift in shifts:
        rolled_q = _roll_augmented_chroma(q_feat, roll_shift)
        sim = (rolled_q.T @ t_feat).astype(np.float32)  # shape (N, M) in [-1, +1]
        signed_roll = roll_shift if roll_shift <= 6 else roll_shift - 12
        key_offset = float(-signed_roll)

        if mode == AlignmentMode.LOCAL_SMITH_WATERMAN:
            res = _chroma_smith_waterman(
                sim,
                query.chroma_times,
                target.chroma_times,
                target_chroma=target.chroma,
                key_offset=key_offset,
                frame_rate_hz=query.chroma_frame_rate_hz,
                cfg=cfg,
            )
        else:
            res = _chroma_subsequence_dtw(
                sim,
                query.chroma_times,
                target.chroma_times,
                target_chroma=target.chroma,
                key_offset=key_offset,
                frame_rate_hz=query.chroma_frame_rate_hz,
                cfg=cfg,
            )

        if res is not None and (best is None or res.similarity_score > best.similarity_score):
            best = res

    return best


def _augment_chroma_with_delta(chroma: np.ndarray, *, weight: float) -> np.ndarray:
    """Append gentle temporal delta-chroma to sharpen rhythmic riff onsets."""
    if weight <= 1e-6:
        return chroma.astype(np.float32)
    delta = np.diff(chroma, axis=1, prepend=chroma[:, :1])
    feat = np.vstack([chroma, np.float32(weight) * delta]).astype(np.float32)
    norms = np.linalg.norm(feat, axis=0, keepdims=True)
    return np.where(norms > 1e-6, feat / np.maximum(norms, np.float32(1e-6)), np.float32(0.0))


def _roll_augmented_chroma(feat: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return feat
    if feat.shape[0] == 12:
        return np.roll(feat, shift, axis=0)
    return np.vstack([np.roll(feat[:12], shift, axis=0), np.roll(feat[12:], shift, axis=0)])


def _chroma_subsequence_dtw(
    sim: np.ndarray,
    q_times: np.ndarray,
    t_times: np.ndarray,
    *,
    target_chroma: np.ndarray,
    key_offset: float,
    frame_rate_hz: float,
    cfg: AlignmentConfig,
) -> ChromaAlignmentResult | None:
    """Unbiased row-vectorized Subsequence DTW over chroma cosine distance `1 - sim`."""
    n, m = sim.shape
    if n < 5 or m < 5:
        return None

    cost = np.float32(1.0) - sim
    inf = np.float32(1e12)
    dp = np.full((n, m), inf, dtype=np.float32)
    ptr = np.zeros((n, m), dtype=np.uint8)
    dp[0, :] = cost[0, :]

    if n > 1:
        dp[1, 1:] = dp[0, :-1] + cost[1, 1:]
        ptr[1, 1:] = 1
        if m > 2:
            c2 = dp[0, :-2] + np.float32(0.5) * (cost[1, 1:-1] + cost[1, 2:]) + np.float32(0.015)
            better = c2 < dp[1, 2:]
            dp[1, 2:] = np.where(better, c2, dp[1, 2:])
            ptr[1, 2:] = np.where(better, 2, ptr[1, 2:])

    for i in range(2, n):
        best = dp[i - 1, :-1] + cost[i, 1:]
        bp = np.ones(m - 1, dtype=np.uint8)

        c21 = dp[i - 2, :-1] + cost[i - 1, 1:] + cost[i, 1:] + np.float32(0.015)
        m21 = c21 < best
        best = np.where(m21, c21, best)
        bp = np.where(m21, 3, bp)

        if m > 2:
            c12 = (
                dp[i - 1, :-2]
                + np.float32(0.5) * (cost[i, 1:-1] + cost[i, 2:])
                + np.float32(0.015)
            )
            m12 = c12 < best[1:]
            best[1:] = np.where(m12, c12, best[1:])
            bp[1:] = np.where(m12, 2, bp[1:])

        dp[i, 1:] = best
        ptr[i, 1:] = bp

    end_j = int(np.argmin(dp[n - 1, :]))
    if not np.isfinite(dp[n - 1, end_j]) or dp[n - 1, end_j] >= inf * 0.5:
        return None

    q_path: list[int] = []
    m_path: list[int] = []
    i, j = n - 1, end_j
    while i >= 0 and j >= 0:
        q_path.append(i)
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
            q_path.append(i - 1)
            m_path.append(j)
            i -= 2
            j -= 1
        else:
            break

    q_path.reverse()
    m_path.reverse()
    return _score_chroma_path(
        sim=sim,
        q_idx=np.array(q_path, dtype=np.int32),
        m_idx=np.array(m_path, dtype=np.int32),
        q_times=q_times,
        t_times=t_times,
        target_chroma=target_chroma,
        key_offset=key_offset,
        frame_rate_hz=frame_rate_hz,
        mode=AlignmentMode.SUBSEQUENCE_DTW,
        cfg=cfg,
    )


def _chroma_smith_waterman(
    sim: np.ndarray,
    q_times: np.ndarray,
    t_times: np.ndarray,
    *,
    target_chroma: np.ndarray,
    key_offset: float,
    frame_rate_hz: float,
    cfg: AlignmentConfig,
) -> ChromaAlignmentResult | None:
    """Local Smith-Waterman alignment over zero-mean chroma similarity (full-song discovery)."""
    n, m = sim.shape
    if n < 5 or m < 5:
        return None

    # Shift similarity baseline so random ~0.0 cosine is gently negative (-0.25) while
    # true harmonic alignment (+0.45..+1.0) accumulates strongly positive local scores.
    s_mat = (sim - np.float32(0.25)).astype(np.float32)

    h = np.zeros((n, m), dtype=np.float32)
    ptr = np.zeros((n, m), dtype=np.uint8)
    h[0, :] = np.maximum(np.float32(0.0), s_mat[0, :])

    if n > 1:
        s11 = h[0, :-1] + s_mat[1, 1:]
        pos = s11 > 0.0
        h[1, 1:] = np.where(pos, s11, 0.0)
        ptr[1, 1:] = np.where(pos, 1, 0)

    step_w = np.float32(0.70)
    for i in range(2, n):
        s11 = h[i - 1, :-1] + s_mat[i, 1:]
        best = np.maximum(np.float32(0.0), s11)
        bp = np.where(s11 > 0.0, np.uint8(1), np.uint8(0))

        s21 = h[i - 2, :-1] + step_w * (s_mat[i - 1, 1:] + s_mat[i, 1:])
        m21 = s21 > best
        best = np.where(m21, s21, best)
        bp = np.where(m21, np.uint8(3), bp)

        if m > 2:
            s12 = h[i - 1, :-2] + step_w * (s_mat[i, 1:-1] + s_mat[i, 2:])
            m12 = s12 > best[1:]
            best[1:] = np.where(m12, s12, best[1:])
            bp[1:] = np.where(m12, np.uint8(2), bp[1:])

        h[i, 1:] = best
        ptr[i, 1:] = bp

    flat_best = int(np.argmax(h))
    end_i, end_j = divmod(flat_best, m)
    if float(h[end_i, end_j]) < cfg.chroma_sw_min_score:
        return None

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

    if len(q_path) < 5:
        return None
    q_path.reverse()
    m_path.reverse()
    return _score_chroma_path(
        sim=sim,
        q_idx=np.array(q_path, dtype=np.int32),
        m_idx=np.array(m_path, dtype=np.int32),
        q_times=q_times,
        t_times=t_times,
        target_chroma=target_chroma,
        key_offset=key_offset,
        frame_rate_hz=frame_rate_hz,
        mode=AlignmentMode.LOCAL_SMITH_WATERMAN,
        cfg=cfg,
    )


def _score_chroma_path(
    *,
    sim: np.ndarray,
    q_idx: np.ndarray,
    m_idx: np.ndarray,
    q_times: np.ndarray,
    t_times: np.ndarray,
    target_chroma: np.ndarray,
    key_offset: float,
    frame_rate_hz: float,
    mode: AlignmentMode,
    cfg: AlignmentConfig,
) -> ChromaAlignmentResult | None:
    if len(q_idx) < 4:
        return None

    qt = q_times[q_idx].astype(np.float64)
    rt = t_times[m_idx].astype(np.float64)
    dt = 1.0 / max(1.0, frame_rate_hz)

    q_start = float(qt[0])
    q_end = min(float(q_times[-1]) + dt, float(qt[-1]) + dt)
    m_start = float(rt[0])
    m_end = min(float(t_times[-1]) + dt, float(rt[-1]) + dt)

    eff_dur = min(q_end - q_start, m_end - m_start)
    if eff_dur < cfg.min_match_duration_sec:
        return None

    # Reject near-static single-chord drones / fadeouts along the matched span
    seg_c = target_chroma[:, m_idx]
    temporal_std = float(np.mean(np.std(seg_c, axis=1)))
    if temporal_std < 0.09:
        return None

    q_var = float(np.var(qt))
    r_var = float(np.var(rt))
    if q_var > 1e-6 and r_var > 1e-6:
        cov = float(np.mean((qt - np.mean(qt)) * (rt - np.mean(rt))))
        tempo_ratio = float(cov / q_var)
        corr = cov / float(np.sqrt(q_var * r_var))
        linearity = float(np.clip(corr * corr, 0.0, 1.0))
    else:
        tempo_ratio = (m_end - m_start) / max(1e-6, q_end - q_start)
        linearity = 0.0

    if not (cfg.min_tempo_ratio <= tempo_ratio <= cfg.max_tempo_ratio):
        return None

    mean_cos = float(np.mean(sim[q_idx, m_idx]))
    # Calibrate zero-mean sharpened chroma cosine onto the same [0, 1] scale as contour score
    base = float(np.clip((mean_cos - 0.12) / 0.88, 0.0, 1.0)) ** 1.15
    dur_factor = min(1.0, eff_dur / max(1.0, cfg.full_confidence_duration_sec))
    lin_factor = 0.55 + 0.45 * linearity
    dyn_factor = min(1.0, temporal_std / 0.18)

    score = float(np.clip(base * dur_factor * lin_factor * dyn_factor, 0.0, 1.0))
    return ChromaAlignmentResult(
        query_start_sec=q_start,
        query_end_sec=q_end,
        match_start_sec=m_start,
        match_end_sec=m_end,
        key_offset_semitones=key_offset,
        tempo_ratio=tempo_ratio,
        mean_cosine=mean_cos,
        path_linearity=linearity,
        similarity_score=score,
        mode=mode,
    )


def _overlaps(cand: CandidateRegion, existing: list[CandidateRegion]) -> bool:
    c_span = max(1e-6, cand.match_end_sec - cand.match_start_sec)
    for other in existing:
        if other.track_id != cand.track_id:
            continue
        inter = min(cand.match_end_sec, other.match_end_sec) - max(
            cand.match_start_sec, other.match_start_sec
        )
        if inter > 0.0:
            o_span = max(1e-6, other.match_end_sec - other.match_start_sec)
            if inter / min(c_span, o_span) >= 0.5:
                return True
    return False
