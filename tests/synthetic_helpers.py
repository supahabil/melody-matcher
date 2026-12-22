"""Synthetic melody & audio generators for deterministic MIR verification tests."""

from __future__ import annotations

import numpy as np

from melody_matcher.ingestion.midi_loader import notes_to_melody_sequence
from melody_matcher.models import MelodySequence, NoteEvent


def make_note_sequence(
    pitches_and_durations: list[tuple[float | None, float]],
    *,
    start_offset: float = 0.0,
) -> list[NoteEvent]:
    """Build contiguous NoteEvents from `(midi_pitch_or_None_for_rest, duration_sec)` pairs."""
    notes: list[NoteEvent] = []
    t = float(start_offset)
    for pitch, dur in pitches_and_durations:
        if pitch is not None and dur > 0.0:
            notes.append(NoteEvent(onset=t, offset=t + dur, pitch_midi=float(pitch)))
        t += float(dur)
    return notes


def transform_notes(
    notes: list[NoteEvent],
    *,
    transpose_semitones: float = 0.0,
    tempo_factor: float = 1.0,
    shift_time_sec: float = 0.0,
) -> list[NoteEvent]:
    """Transpose pitches and scale tempo (`tempo_factor=1.15` makes playback 15% faster)."""
    if tempo_factor <= 0:
        raise ValueError("tempo_factor must be positive")
    t0 = min((n.onset for n in notes), default=0.0)
    out: list[NoteEvent] = []
    for n in notes:
        onset = shift_time_sec + (n.onset - t0) / tempo_factor
        offset = shift_time_sec + (n.offset - t0) / tempo_factor
        out.append(
            NoteEvent(
                onset=onset,
                offset=offset,
                pitch_midi=n.pitch_midi + transpose_semitones,
                confidence=n.confidence,
            )
        )
    return out


def generate_random_melody_notes(
    rng: np.random.Generator,
    *,
    total_duration: float,
    base_midi: int = 62,
    start_offset: float = 0.0,
) -> list[NoteEvent]:
    """Generate a varied melodic random walk in a diatonic/pentatonic scale."""
    scale = np.array([0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19])
    durations = np.array([0.25, 0.35, 0.45, 0.55, 0.70, 0.90])
    idx = int(rng.integers(2, len(scale) - 2))
    t = float(start_offset)
    end_t = start_offset + total_duration
    notes: list[NoteEvent] = []

    while t < end_t - 0.15:
        dur = float(rng.choice(durations))
        dur = min(dur, end_t - t)
        if rng.random() < 0.08:
            # Occasional short musical rest
            t += min(dur, 0.35)
            continue
        step = int(rng.choice([-3, -2, -1, 1, 2, 3]))
        idx = int(np.clip(idx + step, 0, len(scale) - 1))
        notes.append(NoteEvent(onset=t, offset=t + dur, pitch_midi=float(base_midi + scale[idx])))
        t += dur

    return notes


def embed_motif_in_song(
    rng: np.random.Generator,
    motif_notes: list[NoteEvent],
    *,
    track_id: str,
    embed_start_sec: float,
    total_duration_sec: float,
    frame_rate_hz: float = 20.0,
    base_midi: int = 58,
) -> tuple[MelodySequence, list[NoteEvent], float, float]:
    """Embed a motif at `embed_start_sec` surrounded by unrelated random decoy phrases."""
    shifted_motif = transform_notes(motif_notes, shift_time_sec=embed_start_sec)
    motif_end = max(n.offset for n in shifted_motif)
    assert motif_end <= total_duration_sec, "Motif extends beyond total_duration_sec"

    # Leave a small 0.25s breath before/after the motif so boundaries are crisp
    prefix = generate_random_melody_notes(
        rng,
        total_duration=max(0.0, embed_start_sec - 0.25),
        base_midi=base_midi,
        start_offset=0.0,
    )
    suffix = generate_random_melody_notes(
        rng,
        total_duration=max(0.0, total_duration_sec - (motif_end + 0.25)),
        base_midi=base_midi + 5,
        start_offset=motif_end + 0.25,
    )
    all_notes = prefix + shifted_motif + suffix
    seq = notes_to_melody_sequence(
        all_notes,
        track_id=track_id,
        frame_rate_hz=frame_rate_hz,
        duration=total_duration_sec,
        source_type="synthetic",
    )
    return seq, all_notes, embed_start_sec, motif_end


def synthesize_audio_from_notes(
    notes: list[NoteEvent],
    *,
    duration_sec: float,
    sample_rate: int = 22_050,
    timbre: str = "flute",  # "flute" | "brass" | "strings"
    vibrato_depth_semitones: float = 0.0,
    vibrato_rate_hz: float = 5.5,
    noise_level: float = 0.005,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a monophonic audio waveform with distinct timbres for DSP testing."""
    n_samples = round(duration_sec * sample_rate)
    y = np.zeros(n_samples, dtype=np.float32)

    harmonic_profiles: dict[str, list[tuple[int, float]]] = {
        "flute": [(1, 1.0), (2, 0.22), (3, 0.06)],
        "brass": [(1, 0.8), (2, 0.9), (3, 0.65), (4, 0.45), (5, 0.30), (6, 0.18)],
        "strings": [(1, 1.0), (2, 0.55), (3, 0.38), (4, 0.22), (5, 0.12)],
    }
    harmonics = harmonic_profiles.get(timbre, harmonic_profiles["flute"])

    for note in notes:
        s_idx = max(0, round(note.onset * sample_rate))
        e_idx = min(n_samples, round(note.offset * sample_rate))
        length = e_idx - s_idx
        if length <= 16:
            continue

        t = np.arange(length, dtype=np.float64) / float(sample_rate)
        base_hz = 440.0 * (2.0 ** ((note.pitch_midi - 69.0) / 12.0))

        if vibrato_depth_semitones > 0.0:
            semi_mod = vibrato_depth_semitones * np.sin(2.0 * np.pi * vibrato_rate_hz * t)
            inst_hz = base_hz * (2.0 ** (semi_mod / 12.0))
            phase = 2.0 * np.pi * np.cumsum(inst_hz) / float(sample_rate)
        else:
            phase = 2.0 * np.pi * base_hz * t

        sig = np.zeros(length, dtype=np.float64)
        for mult, amp in harmonics:
            if mult * base_hz < 0.45 * sample_rate:
                sig += amp * np.sin(mult * phase)

        # Gentle attack/release envelope to avoid clicks
        env = np.ones(length, dtype=np.float64)
        fade = min(length // 5, int(0.015 * sample_rate))
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)

        y[s_idx:e_idx] += (sig * env).astype(np.float32)

    if noise_level > 0.0:
        gen = rng or np.random.default_rng(42)
        y += gen.normal(0.0, noise_level, size=n_samples).astype(np.float32)

    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 1e-6:
        y = (y / peak * 0.9).astype(np.float32)
    return y
