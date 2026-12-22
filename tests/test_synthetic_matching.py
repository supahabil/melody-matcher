"""End-to-end Phase 2 synthetic verification test suite.

Verifies:
  1. +4 semitone transposition + 15% speedup embedded inside a 35s track among 25 decoys
  2. -5 semitone transposition + 15% slowdown
  3. Full-song-to-full-song shared motif discovery (Local Smith-Waterman)
  4. Real audio waveform synthesis -> pitch extraction -> FAISS -> sDTW across DIFFERENT timbres
  5. Simulated Query-by-Humming (pitch drift + jitter + vibrato + dropout)
  6. Persistence round-trip (save + reload index from disk)
  7. Pre-sliced audio query preserving original file timestamps
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from melody_matcher.engine import MelodySearchEngine
from melody_matcher.ingestion.midi_loader import notes_to_melody_sequence
from melody_matcher.models import AlignmentMode, MelodySequence, NoteEvent, TrackMetadata
from tests.synthetic_helpers import (
    embed_motif_in_song,
    generate_random_melody_notes,
    make_note_sequence,
    synthesize_audio_from_notes,
    transform_notes,
)


def _distinctive_chorus_motif() -> list[NoteEvent]:
    """A 9.5-second distinctive melodic hook with leaps, steps, and rhythm variety."""
    return make_note_sequence(
        [
            (60, 0.45),
            (64, 0.45),
            (67, 0.70),
            (72, 0.60),
            (71, 0.40),
            (69, 0.65),
            (67, 0.55),
            (None, 0.20),
            (65, 0.45),
            (69, 0.45),
            (74, 0.80),
            (72, 0.45),
            (71, 0.45),
            (67, 0.65),
            (64, 0.50),
            (62, 0.50),
            (60, 0.75),
            (67, 0.50),
        ]
    )


def _build_corpus_with_target(
    engine: MelodySearchEngine,
    motif: list[NoteEvent],
    *,
    embed_start_sec: float = 12.0,
    target_duration_sec: float = 35.0,
    num_decoys: int = 25,
    seed: int = 123,
) -> tuple[float, float]:
    """Index 1 target track containing `motif` plus `num_decoys` unrelated tracks."""
    rng = np.random.default_rng(seed)
    target_seq, _, actual_start, actual_end = embed_motif_in_song(
        rng,
        motif,
        track_id="target_song",
        embed_start_sec=embed_start_sec,
        total_duration_sec=target_duration_sec,
    )
    engine.index_sequence(
        target_seq,
        TrackMetadata(
            track_id="target_song",
            title="Hidden Chorus Song",
            artist="Synthetic Band",
            source_type="synthetic",
            duration=target_duration_sec,
        ),
    )

    for idx in range(num_decoys):
        dur = float(rng.uniform(25.0, 45.0))
        decoy_notes = generate_random_melody_notes(
            rng,
            total_duration=dur,
            base_midi=int(rng.integers(54, 70)),
        )
        decoy_seq = notes_to_melody_sequence(
            decoy_notes,
            track_id=f"decoy_{idx:02d}",
            duration=dur,
            source_type="synthetic",
        )
        engine.index_sequence(
            decoy_seq,
            TrackMetadata(
                track_id=f"decoy_{idx:02d}",
                title=f"Decoy Track {idx}",
                artist="Noise Makers",
                source_type="synthetic",
                duration=dur,
            ),
        )

    return actual_start, actual_end


def test_transposed_plus4_and_15pct_faster_recovers_exact_timestamps(tmp_path: Path) -> None:
    """Core MVP benchmark: +4 semitones, +15% tempo, embedded inside a 35s track + 25 decoys."""
    motif = _distinctive_chorus_motif()
    with MelodySearchEngine(tmp_path / "idx") as engine:
        ref_start, ref_end = _build_corpus_with_target(engine, motif, embed_start_sec=12.0)

        # Transform query: +4 semitones higher, 15% faster (1.15x)
        q_notes = transform_notes(motif, transpose_semitones=+4.0, tempo_factor=1.15)
        q_dur = max(n.offset for n in q_notes)
        q_seq = notes_to_melody_sequence(q_notes, track_id="query", duration=q_dur)

        matches = engine.search_sequence(q_seq, top_k=5)
        assert matches, "Expected at least one match"

        top = matches[0]
        assert top.track_id == "target_song"
        assert top.similarity_score > 0.85
        assert abs(top.match_start_sec - ref_start) <= 0.35
        assert abs(top.match_end_sec - ref_end) <= 0.35
        assert abs(top.key_offset_semitones - 4.0) <= 0.25
        assert abs(top.tempo_ratio - 1.15) <= 0.05
        assert "Major 3rd" in top.explanation


def test_transposed_minus5_and_15pct_slower(tmp_path: Path) -> None:
    """Verify downward transposition (-5 st) and slower tempo (0.85x)."""
    motif = _distinctive_chorus_motif()
    with MelodySearchEngine(tmp_path / "idx") as engine:
        ref_start, ref_end = _build_corpus_with_target(engine, motif, embed_start_sec=16.5)

        q_notes = transform_notes(motif, transpose_semitones=-5.0, tempo_factor=0.85)
        q_dur = max(n.offset for n in q_notes)
        q_seq = notes_to_melody_sequence(q_notes, track_id="query_slow", duration=q_dur)

        matches = engine.search_sequence(q_seq, top_k=5)
        assert matches
        top = matches[0]
        assert top.track_id == "target_song"
        assert top.similarity_score > 0.82
        assert abs(top.match_start_sec - ref_start) <= 0.40
        assert abs(top.match_end_sec - ref_end) <= 0.40
        assert abs(top.key_offset_semitones - (-5.0)) <= 0.25
        assert abs(top.tempo_ratio - 0.85) <= 0.05


def test_full_song_to_full_song_local_motif_discovery(tmp_path: Path) -> None:
    """Two full tracks (32s and 40s) sharing only a hidden 9.5s motif (transposed +3 st, 1.15x)."""
    motif = _distinctive_chorus_motif()
    rng_query = np.random.default_rng(999)

    with MelodySearchEngine(tmp_path / "idx") as engine:
        ref_start, ref_end = _build_corpus_with_target(
            engine,
            motif,
            embed_start_sec=20.0,
            target_duration_sec=40.0,
            num_decoys=15,
        )

        # Hide the transformed motif inside a completely different 32s query song at t=11.0s
        transformed = transform_notes(motif, transpose_semitones=+3.0, tempo_factor=1.15)
        query_song, _, q_motif_start, q_motif_end = embed_motif_in_song(
            rng_query,
            transformed,
            track_id="full_query_song",
            embed_start_sec=11.0,
            total_duration_sec=32.0,
            base_midi=65,
        )

        matches = engine.search_sequence(
            query_song,
            top_k=5,
            alignment_mode=AlignmentMode.AUTO,
        )
        assert matches
        top = matches[0]
        assert top.track_id == "target_song"
        assert top.alignment_mode == AlignmentMode.LOCAL_SMITH_WATERMAN
        assert top.similarity_score > 0.80
        assert abs(top.query_start_sec - q_motif_start) <= 0.50
        assert abs(top.query_end_sec - q_motif_end) <= 0.50
        assert abs(top.match_start_sec - ref_start) <= 0.50
        assert abs(top.match_end_sec - ref_end) <= 0.50
        assert abs(top.key_offset_semitones - 3.0) <= 0.30
        assert abs(top.tempo_ratio - 1.15) <= 0.06


def test_end_to_end_audio_wav_different_timbres_transposed_and_sped_up(tmp_path: Path) -> None:
    """Full DSP test: brass WAV indexed -> flute WAV (+4 st, +15% faster, vibrato) queried."""
    sf = pytest.importorskip("soundfile")

    motif = _distinctive_chorus_motif()
    rng = np.random.default_rng(77)

    # Build a 28s reference song (brass timbre) with the motif embedded at t=9.0s
    _, ref_all_notes, ref_start, ref_end = embed_motif_in_song(
        rng,
        motif,
        track_id="brass_song",
        embed_start_sec=9.0,
        total_duration_sec=28.0,
    )
    sr = 22_050
    ref_wav_path = tmp_path / "ref_brass.wav"
    ref_audio = synthesize_audio_from_notes(
        ref_all_notes,
        duration_sec=28.0,
        sample_rate=sr,
        timbre="brass",
        noise_level=0.004,
        rng=rng,
    )
    sf.write(str(ref_wav_path), ref_audio, sr)

    # Build a query WAV (soft flute timbre + vibrato) transposed +4 st and 15% faster
    q_notes = transform_notes(motif, transpose_semitones=+4.0, tempo_factor=1.15)
    q_dur = max(n.offset for n in q_notes) + 0.3
    q_wav_path = tmp_path / "query_flute.wav"
    q_audio = synthesize_audio_from_notes(
        q_notes,
        duration_sec=q_dur,
        sample_rate=sr,
        timbre="flute",
        vibrato_depth_semitones=0.18,
        noise_level=0.004,
        rng=rng,
    )
    sf.write(str(q_wav_path), q_audio, sr)

    with MelodySearchEngine(tmp_path / "idx_audio") as engine:
        # Add 10 decoy tracks so retrieval actually discriminates
        for idx in range(10):
            d_notes = generate_random_melody_notes(rng, total_duration=25.0, base_midi=60)
            d_seq = notes_to_melody_sequence(d_notes, track_id=f"d_{idx}", duration=25.0)
            engine.index_sequence(
                d_seq,
                TrackMetadata(track_id=f"d_{idx}", title=f"Decoy {idx}", duration=25.0),
            )

        windows_added = engine.index_audio_file(
            ref_wav_path,
            track_id="brass_song",
            title="Brass Anthem",
            artist="Synth Orchestra",
        )
        assert windows_added > 10

        matches = engine.search_audio(q_wav_path, top_k=5)
        assert matches, "Expected audio-to-audio match across timbres"
        top = matches[0]
        assert top.track_id == "brass_song"
        assert top.similarity_score > 0.72
        assert abs(top.match_start_sec - ref_start) <= 0.60
        assert abs(top.match_end_sec - ref_end) <= 0.60
        assert abs(top.key_offset_semitones - 4.0) <= 0.50
        assert abs(top.tempo_ratio - 1.15) <= 0.08


def test_presliced_audio_query_preserves_original_timestamps(tmp_path: Path) -> None:
    """Querying a slice [start_sec, end_sec] of a longer file reports original query timestamps."""
    sf = pytest.importorskip("soundfile")

    motif = _distinctive_chorus_motif()
    rng = np.random.default_rng(55)
    sr = 22_050

    _, ref_notes, ref_start, ref_end = embed_motif_in_song(
        rng,
        motif,
        track_id="ref_track",
        embed_start_sec=6.0,
        total_duration_sec=22.0,
    )
    ref_path = tmp_path / "ref.wav"
    sf.write(
        str(ref_path),
        synthesize_audio_from_notes(ref_notes, duration_sec=22.0, sample_rate=sr, timbre="strings"),
        sr,
    )

    # Put the transposed query motif inside a longer query file at [8.0s .. 16.3s]
    shifted_motif = transform_notes(motif, transpose_semitones=+2.0, tempo_factor=1.10)
    _, q_song_notes, q_embed_start, q_embed_end = embed_motif_in_song(
        rng,
        shifted_motif,
        track_id="q_full",
        embed_start_sec=8.0,
        total_duration_sec=22.0,
    )
    q_path = tmp_path / "q_full.wav"
    sf.write(
        str(q_path),
        synthesize_audio_from_notes(q_song_notes, duration_sec=22.0, sample_rate=sr, timbre="flute"),
        sr,
    )

    with MelodySearchEngine(tmp_path / "idx_slice") as engine:
        engine.index_audio_file(ref_path, track_id="ref_track", title="Ref Track")
        matches = engine.search_audio(
            q_path,
            start_sec=q_embed_start,
            end_sec=q_embed_end,
            top_k=3,
        )
        assert matches
        top = matches[0]
        assert top.track_id == "ref_track"
        assert top.query_start_sec >= q_embed_start - 0.2
        assert top.query_end_sec <= q_embed_end + 0.4
        assert abs(top.match_start_sec - ref_start) <= 0.60
        assert abs(top.match_end_sec - ref_end) <= 0.60


def test_simulated_query_by_humming_with_drift_jitter_and_dropout(tmp_path: Path) -> None:
    """Future QbH readiness: gradual +0.7 st vocal drift, ±0.22 st jitter, and brief dropout."""
    motif = _distinctive_chorus_motif()
    rng = np.random.default_rng(314)

    with MelodySearchEngine(tmp_path / "idx_qbh") as engine:
        ref_start, ref_end = _build_corpus_with_target(engine, motif, embed_start_sec=10.0)

        # Simulate a human singing the hook a minor 3rd lower, 8% slower, with vocal imperfections
        sung_notes = transform_notes(motif, transpose_semitones=-3.0, tempo_factor=0.92)
        sung_dur = max(n.offset for n in sung_notes)
        base_seq = notes_to_melody_sequence(sung_notes, track_id="hum", duration=sung_dur)

        pitch = base_seq.pitch_midi.copy()
        voicing = base_seq.voicing.copy()
        voiced = np.isfinite(pitch)
        # Gradual +0.7 semitone vocal drift + vibrato + random singing jitter
        drift = np.linspace(0.0, 0.7, len(pitch), dtype=np.float32)
        jitter = rng.normal(0.0, 0.22, size=len(pitch)).astype(np.float32)
        pitch[voiced] = pitch[voiced] + drift[voiced] + jitter[voiced]
        # Brief 150 ms consonant dropout in the middle
        mid = len(pitch) // 2
        pitch[mid : mid + 3] = np.nan
        voicing[mid : mid + 3] = 0.0

        hum_seq = MelodySequence(
            track_id="mic_query",
            times=base_seq.times,
            pitch_midi=pitch,
            voicing=voicing,
            duration=sung_dur,
            frame_rate_hz=base_seq.frame_rate_hz,
            source_type="mic",
        )

        matches = engine.search_sequence(hum_seq, top_k=5)
        assert matches
        top = matches[0]
        assert top.track_id == "target_song"
        assert top.similarity_score > 0.65
        assert abs(top.match_start_sec - ref_start) <= 0.60
        assert abs(top.match_end_sec - ref_end) <= 0.60


def test_index_persistence_roundtrip(tmp_path: Path) -> None:
    """Verify SQLite + FAISS/NumPy index saves cleanly and reloads identical search results."""
    motif = _distinctive_chorus_motif()
    idx_dir = tmp_path / "persisted"

    with MelodySearchEngine(idx_dir) as engine:
        ref_start, _ = _build_corpus_with_target(engine, motif, embed_start_sec=14.0, num_decoys=10)
        assert engine.store.count_tracks() == 11

    q_notes = transform_notes(motif, transpose_semitones=+4.0, tempo_factor=1.15)
    q_seq = notes_to_melody_sequence(q_notes, track_id="q", duration=max(n.offset for n in q_notes))

    with MelodySearchEngine(idx_dir) as reopened:
        assert reopened.store.count_tracks() == 11
        assert reopened.vector_index.size == reopened.store.count_windows()
        matches = reopened.search_sequence(q_seq, top_k=3)
        assert matches
        assert matches[0].track_id == "target_song"
        assert abs(matches[0].match_start_sec - ref_start) <= 0.35
