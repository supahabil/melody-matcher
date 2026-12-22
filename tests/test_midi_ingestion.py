"""Unit tests for MIDI ingestion and automatic lead-melody track selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from melody_matcher.ingestion.midi_loader import load_midi_melody


def test_midi_lead_track_selection(tmp_path: Path) -> None:
    """Ensure lead melody track is selected over drums, bass, and polyphonic piano chords."""
    pretty_midi = pytest.importorskip("pretty_midi")

    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)

    # 1. Drum track (should be ignored)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    for beat in range(16):
        drums.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=beat * 0.5, end=beat * 0.5 + 0.1))
    pm.instruments.append(drums)

    # 2. Bass track (low register, should be deprioritized)
    bass = pretty_midi.Instrument(program=33, is_drum=False, name="Electric Bass")
    for beat, p in enumerate([36, 36, 41, 41, 43, 43, 36, 36]):
        bass.notes.append(pretty_midi.Note(velocity=90, pitch=p, start=beat * 1.0, end=beat * 1.0 + 0.9))
    pm.instruments.append(bass)

    # 3. Polyphonic chord accompaniment
    chords = pretty_midi.Instrument(program=0, is_drum=False, name="Piano Chords")
    for bar, triad in enumerate([(48, 52, 55), (53, 57, 60), (55, 59, 62), (48, 52, 55)]):
        for p in triad:
            chords.notes.append(
                pretty_midi.Note(velocity=70, pitch=p, start=bar * 2.0, end=bar * 2.0 + 1.9)
            )
    pm.instruments.append(chords)

    # 4. Monophonic lead vocal melody (target)
    lead = pretty_midi.Instrument(program=73, is_drum=False, name="Lead Vocal")
    lead_pitches = [64, 67, 72, 71, 69, 67, 65, 64, 62, 64, 67, 74, 72, 71, 67, 64]
    for i, p in enumerate(lead_pitches):
        lead.notes.append(pretty_midi.Note(velocity=105, pitch=p, start=i * 0.5, end=i * 0.5 + 0.45))
    pm.instruments.append(lead)

    midi_path = tmp_path / "band_arrangement.mid"
    pm.write(str(midi_path))

    seq, meta = load_midi_melody(midi_path, title="Test Arrangement", artist="Unit Test")
    assert meta.extra["selected_instrument"] == "Lead Vocal"
    assert meta.extra["note_count"] == len(lead_pitches)
    assert seq.num_frames > 100
    assert seq.voiced_mask.sum() > 100
