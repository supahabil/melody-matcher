"""Calibrated similarity scoring and human-readable match explanations."""

from __future__ import annotations

import math

import numpy as np

from melody_matcher.config import AlignmentConfig
from melody_matcher.models import AlignmentPath, MatchResult, MelodySequence, TrackMetadata

_INTERVAL_NAMES: dict[int, str] = {
    0: "Unison / same key",
    1: "Minor 2nd",
    2: "Major 2nd",
    3: "Minor 3rd",
    4: "Major 3rd",
    5: "Perfect 4th",
    6: "Tritone",
    7: "Perfect 5th",
    8: "Minor 6th",
    9: "Major 6th",
    10: "Minor 7th",
    11: "Major 7th",
    12: "Octave",
}


def describe_key_offset(semitones: float) -> str:
    """Format a semitone offset into a readable musical interval description."""
    rounded = round(semitones)
    if rounded == 0 and abs(semitones) < 0.35:
        return "Same key (0 st)"
    sign = "+" if semitones >= 0 else "-"
    direction = "higher" if semitones >= 0 else "lower"
    abs_rounded = abs(rounded)
    interval = _INTERVAL_NAMES.get(abs_rounded % 12, "")
    if abs_rounded >= 12:
        octaves = abs_rounded // 12
        rem = abs_rounded % 12
        if rem == 0:
            interval = f"{octaves} octave" + ("s" if octaves > 1 else "")
        else:
            interval = f"{octaves} oct + {_INTERVAL_NAMES.get(rem, f'{rem} st')}"
    return f"{sign}{abs(semitones):.1f} st ({interval} {direction})"


def describe_tempo_ratio(tempo_ratio: float) -> str:
    """Format `tempo_ratio = query_speed / match_speed` into a plain-English label."""
    pct = (tempo_ratio - 1.0) * 100.0
    if abs(pct) < 2.5:
        return f"Same tempo ({tempo_ratio:.2f}x)"
    if pct > 0:
        return f"Query {tempo_ratio:.2f}x faster (+{pct:.0f}%)"
    return f"Query {tempo_ratio:.2f}x slower ({pct:.0f}%)"


def format_timestamp(seconds: float) -> str:
    """Format seconds as M:SS.s."""
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    rem = s - 60 * mins
    return f"{mins}:{rem:04.1f}"


def compute_similarity_score(
    path: AlignmentPath,
    *,
    config: AlignmentConfig | None = None,
) -> float:
    """Compute a calibrated [0.0, 1.0] melodic similarity score from an AlignmentPath."""
    cfg = config or AlignmentConfig()

    q_dur = max(0.0, path.query_end_sec - path.query_start_sec)
    m_dur = max(0.0, path.match_end_sec - path.match_start_sec)
    effective_dur = min(q_dur, m_dur, path.matched_voiced_duration_sec)

    if effective_dur < cfg.min_match_duration_sec:
        return 0.0
    if not (cfg.min_tempo_ratio <= path.tempo_ratio <= cfg.max_tempo_ratio):
        return 0.0
    # Reject flat single-note / drone matches
    if path.matched_pitch_std_semitones < 0.35:
        return 0.0

    # Exponential decay on mean pitch error after key alignment
    pitch_score = math.exp(-path.pitch_mae_semitones / max(0.25, cfg.pitch_tolerance_semitones))

    # Smooth duration confidence ramp (prevents tiny overlaps outranking full hooks)
    dur_factor = min(1.0, effective_dur / max(1.0, cfg.full_confidence_duration_sec))

    # Warping smoothness (linear constant-tempo matches score ~1.0)
    linearity_factor = 0.55 + 0.45 * float(np.clip(path.path_linearity, 0.0, 1.0))

    # Voiced overlap consistency (both tracks actively carrying melody)
    voicing_factor = 0.45 + 0.55 * float(np.clip(path.voiced_agreement, 0.0, 1.0))

    # Penalize near-monotone matches smoothly between 0.35 and 1.2 semitones std
    melodic_complexity = min(1.0, max(0.25, path.matched_pitch_std_semitones / 1.2))

    score = pitch_score * dur_factor * linearity_factor * voicing_factor * melodic_complexity
    return float(np.clip(score, 0.0, 1.0))


def build_match_result(
    *,
    metadata: TrackMetadata,
    query: MelodySequence,
    target: MelodySequence,
    path: AlignmentPath,
    config: AlignmentConfig | None = None,
    include_aligned_contours: bool = True,
) -> MatchResult:
    """Convert a verified AlignmentPath + TrackMetadata into an explainable MatchResult."""
    score = compute_similarity_score(path, config=config)

    key_desc = describe_key_offset(path.key_offset_semitones)
    tempo_desc = describe_tempo_ratio(path.tempo_ratio)
    q_span = f"{format_timestamp(path.query_start_sec)}–{format_timestamp(path.query_end_sec)}"
    m_span = f"{format_timestamp(path.match_start_sec)}–{format_timestamp(path.match_end_sec)}"
    explanation = (
        f"Matched query {q_span} to track {m_span} | "
        f"Key: {key_desc} | Tempo: {tempo_desc} | "
        f"Avg pitch error: {path.pitch_mae_semitones:.2f} st"
    )

    aligned_q_t = query.times[path.query_indices].copy() if include_aligned_contours else None
    aligned_q_p = query.pitch_midi[path.query_indices].copy() if include_aligned_contours else None
    aligned_m_t = target.times[path.match_indices].copy() if include_aligned_contours else None
    aligned_m_p = target.pitch_midi[path.match_indices].copy() if include_aligned_contours else None

    return MatchResult(
        track_id=metadata.track_id,
        title=metadata.title,
        artist=metadata.artist,
        source_path=metadata.source_path,
        source_type=metadata.source_type,
        similarity_score=score,
        query_start_sec=path.query_start_sec,
        query_end_sec=path.query_end_sec,
        match_start_sec=path.match_start_sec,
        match_end_sec=path.match_end_sec,
        key_offset_semitones=path.key_offset_semitones,
        tempo_ratio=path.tempo_ratio,
        pitch_mae_semitones=path.pitch_mae_semitones,
        explanation=explanation,
        alignment_mode=path.mode,
        aligned_query_times=aligned_q_t,
        aligned_query_pitch=aligned_q_p,
        aligned_match_times=aligned_m_t,
        aligned_match_pitch=aligned_m_p,
    )
