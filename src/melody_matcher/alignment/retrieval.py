"""Stage A: Multi-scale FAISS candidate retrieval with temporal Hough diagonal voting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from melody_matcher.config import RepresentationConfig, RetrievalConfig
from melody_matcher.indexing.store import MelodyStore
from melody_matcher.indexing.vector_index import VectorIndex
from melody_matcher.models import CandidateRegion, ContourWindow, MelodySequence
from melody_matcher.representation.windowing import extract_multiscale_query_windows


@dataclass(slots=True)
class _WindowVote:
    q_start: float
    q_end: float
    t_start: float
    t_end: float
    offset: float  # t_start - scale * q_start
    key_diff: float  # q_mean_pitch - t_mean_pitch
    cosine: float


def retrieve_candidates(
    query: MelodySequence,
    vector_index: VectorIndex,
    store: MelodyStore,
    *,
    rep_config: RepresentationConfig | None = None,
    ret_config: RetrievalConfig | None = None,
    exclude_track_ids: set[str] | None = None,
) -> list[CandidateRegion]:
    """Retrieve and rank coarse candidate `(track_id, time_region)` matches.

    Runs a single batched FAISS query across all tempo scales, then clusters hits
    along consistent temporal diagonals (`t_start - scale * q_start ≈ const`).
    """
    rep_cfg = rep_config or RepresentationConfig()
    ret_cfg = ret_config or RetrievalConfig()
    excluded = exclude_track_ids or set()

    if vector_index.size == 0 or query.num_frames == 0:
        return []

    scaled_batches = extract_multiscale_query_windows(query, config=rep_cfg)
    if not scaled_batches:
        return []

    # Flatten all scales into a single batched matrix for one FAISS call
    flat_meta: list[tuple[float, ContourWindow]] = []
    flat_vecs: list[np.ndarray] = []
    for scale, windows in scaled_batches:
        for w in windows:
            flat_meta.append((scale, w))
            flat_vecs.append(w.vector)

    if not flat_vecs:
        return []

    query_matrix = np.vstack(flat_vecs).astype(np.float32)
    scores, ids = vector_index.search(query_matrix, top_k=ret_cfg.top_k_per_window)

    # Batch-fetch window metadata for all surviving FAISS hits
    valid_mask = (ids >= 0) & (scores >= ret_cfg.min_window_cosine)
    hit_ids = ids[valid_mask].tolist()
    if not hit_ids:
        return []

    win_lookup = store.get_windows_by_ids(hit_ids)

    # Group votes by (track_id, scale)
    grouped: dict[tuple[str, float], list[_WindowVote]] = defaultdict(list)
    for row_idx, (scale, q_win) in enumerate(flat_meta):
        row_scores = scores[row_idx]
        row_ids = ids[row_idx]
        for sim, vid in zip(row_scores, row_ids):
            if vid < 0 or sim < ret_cfg.min_window_cosine:
                continue
            rec = win_lookup.get(int(vid))
            if rec is None or rec.track_id in excluded:
                continue
            offset = rec.start_sec - scale * q_win.start_sec
            grouped[(rec.track_id, scale)].append(
                _WindowVote(
                    q_start=q_win.start_sec,
                    q_end=q_win.end_sec,
                    t_start=rec.start_sec,
                    t_end=rec.end_sec,
                    offset=offset,
                    key_diff=q_win.mean_pitch_midi - rec.mean_pitch_midi,
                    cosine=float(sim),
                )
            )

    if not grouped:
        return []

    # Cluster each (track_id, scale) along the 1D offset axis (boundary-free Hough voting)
    raw_candidates: list[CandidateRegion] = []
    tol = float(ret_cfg.hough_offset_bin_sec)

    for (track_id, scale), votes in grouped.items():
        votes.sort(key=lambda v: v.offset)
        clusters = _cluster_votes_by_offset(votes, tolerance=tol)
        for cluster in clusters:
            # Keep best hit per distinct query window start to prevent duplicate inflation
            best_by_q: dict[int, _WindowVote] = {}
            for v in cluster:
                q_key = round(v.q_start * 10.0)
                prev = best_by_q.get(q_key)
                if prev is None or v.cosine > prev.cosine:
                    best_by_q[q_key] = v

            dedup = list(best_by_q.values())
            vote_score = float(sum(v.cosine * v.cosine for v in dedup))
            q_start = min(v.q_start for v in dedup)
            q_end = max(v.q_end for v in dedup)
            t_start = min(v.t_start for v in dedup)
            t_end = max(v.t_end for v in dedup)
            est_key = float(np.median([v.key_diff for v in dedup]))

            raw_candidates.append(
                CandidateRegion(
                    track_id=track_id,
                    query_start_sec=q_start,
                    query_end_sec=q_end,
                    match_start_sec=t_start,
                    match_end_sec=t_end,
                    estimated_tempo_ratio=scale,
                    estimated_key_offset=est_key,
                    vote_score=vote_score,
                    vote_count=len(dedup),
                )
            )

    # Sort descending by vote_score and cap candidates per track so long songs don't starve short ones
    raw_candidates.sort(key=lambda c: (c.vote_score, c.vote_count), reverse=True)
    kept: list[CandidateRegion] = []
    per_track: dict[str, int] = defaultdict(int)
    for cand in raw_candidates:
        if len(kept) >= ret_cfg.max_candidates:
            break
        if per_track[cand.track_id] >= ret_cfg.max_candidates_per_track:
            continue
        if _overlaps_existing(cand, kept):
            continue
        kept.append(cand)
        per_track[cand.track_id] += 1

    return kept


def _cluster_votes_by_offset(
    sorted_votes: list[_WindowVote],
    *,
    tolerance: float,
) -> list[list[_WindowVote]]:
    """Greedy 1D clustering of offset-sorted votes without fixed-bin boundary splits."""
    if not sorted_votes:
        return []
    clusters: list[list[_WindowVote]] = []
    current: list[_WindowVote] = [sorted_votes[0]]
    anchor = sorted_votes[0].offset

    for vote in sorted_votes[1:]:
        if vote.offset - anchor <= tolerance:
            current.append(vote)
        else:
            clusters.append(current)
            current = [vote]
            anchor = vote.offset
    clusters.append(current)
    return clusters


def _overlaps_existing(
    candidate: CandidateRegion,
    existing: list[CandidateRegion],
    *,
    min_overlap_ratio: float = 0.5,
) -> bool:
    """Suppress duplicate candidates targeting the same time span of the same track."""
    c_span = max(1e-6, candidate.match_end_sec - candidate.match_start_sec)
    for other in existing:
        if other.track_id != candidate.track_id:
            continue
        inter = min(candidate.match_end_sec, other.match_end_sec) - max(
            candidate.match_start_sec, other.match_start_sec
        )
        if inter <= 0.0:
            continue
        o_span = max(1e-6, other.match_end_sec - other.match_start_sec)
        if inter / min(c_span, o_span) >= min_overlap_ratio:
            return True
    return False
