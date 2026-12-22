"""Two-stage melodic retrieval, local subsequence alignment, and explainable scoring."""

from melody_matcher.alignment.aligner import (
    align_local_smith_waterman,
    align_melodies,
    align_subsequence_dtw,
    estimate_key_offset,
)
from melody_matcher.alignment.retrieval import retrieve_candidates
from melody_matcher.alignment.scorer import build_match_result, compute_similarity_score

__all__ = [
    "align_local_smith_waterman",
    "align_melodies",
    "align_subsequence_dtw",
    "build_match_result",
    "compute_similarity_score",
    "estimate_key_offset",
    "retrieve_candidates",
]
