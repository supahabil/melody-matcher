"""Unit tests verifying key invariance and tempo-scale invariance of contour windows."""

from __future__ import annotations

import numpy as np

from melody_matcher.config import RepresentationConfig
from melody_matcher.ingestion.midi_loader import notes_to_melody_sequence
from melody_matcher.representation.windowing import (
    encode_contour_segment,
    extract_contour_windows,
)
from tests.synthetic_helpers import make_note_sequence, transform_notes


def _sample_hook():
    return make_note_sequence(
        [
            (60, 0.50),
            (64, 0.50),
            (67, 0.75),
            (65, 0.25),
            (64, 0.50),
            (62, 0.50),
            (60, 0.50),
            (67, 0.50),
            (71, 0.75),
            (72, 0.75),
        ]
    )


def test_key_transposition_invariance() -> None:
    """Shifting a melody by +7 semitones must produce an identical contour vector."""
    notes = _sample_hook()
    shifted = transform_notes(notes, transpose_semitones=7.0)

    seq_orig = notes_to_melody_sequence(notes, track_id="orig", duration=5.5)
    seq_shift = notes_to_melody_sequence(shifted, track_id="shift", duration=5.5)

    enc_a = encode_contour_segment(seq_orig.times, seq_orig.pitch_midi, start_sec=0.0, end_sec=4.0)
    enc_b = encode_contour_segment(seq_shift.times, seq_shift.pitch_midi, start_sec=0.0, end_sec=4.0)
    assert enc_a is not None and enc_b is not None

    vec_a, mean_a = enc_a
    vec_b, mean_b = enc_b

    cosine = float(np.dot(vec_a, vec_b))
    assert cosine > 0.9999
    assert abs((mean_b - mean_a) - 7.0) < 1e-4


def test_tempo_scale_invariance() -> None:
    """A melody sped up by 1.15x must match the original at tempo_scale=1.15."""
    cfg = RepresentationConfig(window_sec=4.0, index_hop_sec=0.5)
    notes = _sample_hook()
    faster = transform_notes(notes, transpose_semitones=4.0, tempo_factor=1.15)

    seq_ref = notes_to_melody_sequence(notes, track_id="ref", duration=5.5)
    seq_fast = notes_to_melody_sequence(faster, track_id="fast", duration=5.5 / 1.15)

    ref_wins = extract_contour_windows(seq_ref, config=cfg, tempo_scale=1.0)
    q_wins = extract_contour_windows(seq_fast, config=cfg, tempo_scale=1.15)
    assert ref_wins and q_wins

    cosine = float(np.dot(ref_wins[0].vector, q_wins[0].vector))
    assert cosine > 0.98
    assert abs((q_wins[0].mean_pitch_midi - ref_wins[0].mean_pitch_midi) - 4.0) < 0.25


def test_monotone_window_is_rejected() -> None:
    """A flat single-note drone must be skipped so it cannot cause false positives."""
    flat_notes = make_note_sequence([(60, 5.0)])
    seq = notes_to_melody_sequence(flat_notes, track_id="drone", duration=5.0)
    wins = extract_contour_windows(seq)
    assert wins == []
