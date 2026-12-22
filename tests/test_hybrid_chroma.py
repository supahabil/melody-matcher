"""Unit tests for Phase 2.5 sharpened CQT chroma extraction, 12-shift invariance, and fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from melody_matcher.engine import MelodySearchEngine
from melody_matcher.extraction.pitch_tracker import extract_melody_from_audio
from melody_matcher.representation.chroma import (
    extract_chroma_windows,
    extract_multiscale_chroma_query_windows,
)
from tests.synthetic_helpers import (
    embed_motif_in_song,
    make_note_sequence,
    synthesize_audio_from_notes,
    transform_notes,
)


def test_chroma_12shift_key_invariance() -> None:
    """A melody transposed +5 semitones must match in chroma FAISS window space at key_offset=+5."""
    sr = 22_050
    motif = make_note_sequence(
        [
            (48, 0.6),
            (52, 0.6),
            (55, 0.6),
            (53, 0.6),
            (50, 0.6),
            (55, 0.6),
            (57, 0.6),
            (60, 0.8),
        ]
    )
    dur = max(n.offset for n in motif)
    y_ref = synthesize_audio_from_notes(motif, duration_sec=dur, sample_rate=sr, timbre="brass")
    y_q = synthesize_audio_from_notes(
        transform_notes(motif, transpose_semitones=+5.0),
        duration_sec=dur,
        sample_rate=sr,
        timbre="flute",
    )

    seq_ref = extract_melody_from_audio(y_ref, sr, track_id="ref")
    seq_q = extract_melody_from_audio(y_q, sr, track_id="q")
    assert seq_ref.chroma is not None and seq_q.chroma is not None

    ref_wins = extract_chroma_windows(seq_ref)
    q_batches = extract_multiscale_chroma_query_windows(seq_q)
    assert ref_wins and q_batches

    best_sim = -1.0
    best_key = 0
    for scale, key_off, wins in q_batches:
        if abs(scale - 1.0) > 1e-3:
            continue
        for qw in wins:
            sim = float(np.dot(qw.vector, ref_wins[0].vector))
            if sim > best_sim:
                best_sim = sim
                best_key = key_off

    assert best_sim > 0.85
    assert best_key == 5


def test_low_bassline_c1_recovered_via_hybrid_engine(tmp_path: Path) -> None:
    """Verify deep bass riffs below E2 (e.g. D2=73Hz / A1=55Hz) match via the hybrid chroma track."""
    sf = pytest.importorskip("soundfile")
    sr = 22_050
    rng = np.random.default_rng(101)

    # Low bassline riff in D2 (MIDI 38) / A1 (MIDI 33) — below contour fmin E2 (MIDI 40)!
    bass_riff = make_note_sequence(
        [
            (38, 0.40),
            (38, 0.40),
            (38, 0.40),
            (38, 0.25),
            (33, 0.55),
            (38, 0.40),
            (38, 0.40),
            (38, 0.40),
            (38, 0.25),
            (33, 0.55),
            (38, 0.40),
            (38, 0.40),
            (40, 0.40),
            (33, 0.60),
        ]
    )
    _, full_notes, ref_s, ref_e = embed_motif_in_song(
        rng,
        bass_riff,
        track_id="bass_song",
        embed_start_sec=6.0,
        total_duration_sec=18.0,
        base_midi=55,
    )
    ref_wav = tmp_path / "ref_bass.wav"
    sf.write(
        str(ref_wav),
        synthesize_audio_from_notes(full_notes, duration_sec=18.0, sample_rate=sr, timbre="brass"),
        sr,
    )

    q_riff = transform_notes(bass_riff, transpose_semitones=+2.0, tempo_factor=1.08)
    q_dur = max(n.offset for n in q_riff) + 0.2
    q_wav = tmp_path / "query_bass.wav"
    sf.write(
        str(q_wav),
        synthesize_audio_from_notes(q_riff, duration_sec=q_dur, sample_rate=sr, timbre="strings"),
        sr,
    )

    with MelodySearchEngine(tmp_path / "idx") as engine:
        engine.index_audio_file(ref_wav, track_id="bass_song", title="Low Bass Track")
        assert engine.chroma_index.size > 0
        matches = engine.search_audio(q_wav, top_k=3, min_score=0.20)
        assert matches
        top = matches[0]
        assert top.track_id == "bass_song"
        assert abs(top.match_start_sec - ref_s) <= 0.8
        assert abs(top.match_end_sec - ref_e) <= 0.8
        # Pitch-class key shift must be +2 st (modulo octave when fundamental crosses fmin)
        mod12_err = abs(((top.key_offset_semitones - 2.0 + 6.0) % 12.0) - 6.0)
        assert mod12_err <= 0.5
        assert abs(top.tempo_ratio - 1.08) <= 0.08
