"""MIDI ingestion with automatic lead-melody track selection and contour rendering."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from melody_matcher.models import MelodySequence, NoteEvent, TrackMetadata

# General MIDI program numbers strongly associated with lead vocal / melody lines
_LEAD_PROGRAMS: set[int] = set(range(40, 88)) | {0, 24, 25, 26, 27, 29, 30}
_MELODY_NAME_HINTS: tuple[str, ...] = (
    "vocal",
    "voice",
    "melody",
    "lead",
    "singer",
    "vox",
    "solo",
    "flute",
    "sax",
)
_ACCOMP_NAME_HINTS: tuple[str, ...] = (
    "bass",
    "drum",
    "perc",
    "chord",
    "pad",
    "accomp",
    "rhythm",
)


def notes_to_melody_sequence(
    notes: Iterable[NoteEvent],
    *,
    track_id: str,
    frame_rate_hz: float = 20.0,
    duration: float | None = None,
    source_type: str = "midi",
    skyline: bool = True,
) -> MelodySequence:
    """Rasterize discrete NoteEvents onto a uniform pitch-contour grid.

    When multiple notes overlap (polyphony), `skyline=True` selects the highest
    sounding pitch at each frame — a standard MIR heuristic for lead melodies.
    """
    note_list = sorted(
        (n for n in notes if n.offset > n.onset),
        key=lambda n: (n.onset, -n.pitch_midi),
    )
    if duration is None:
        duration = max((n.offset for n in note_list), default=0.0)
    duration = max(0.0, float(duration))

    num_frames = int(np.ceil(duration * frame_rate_hz)) + 1 if duration > 0 else 0
    times = (np.arange(num_frames, dtype=np.float32) / np.float32(frame_rate_hz))
    pitch = np.full(num_frames, np.nan, dtype=np.float32)
    voicing = np.zeros(num_frames, dtype=np.float32)

    if num_frames == 0 or not note_list:
        return MelodySequence(
            track_id=track_id,
            times=times,
            pitch_midi=pitch,
            voicing=voicing,
            duration=duration,
            frame_rate_hz=frame_rate_hz,
            notes=note_list,
            source_type=source_type,
        )

    for note in note_list:
        start_idx = max(0, int(np.floor(note.onset * frame_rate_hz)))
        end_idx = min(num_frames, int(np.ceil(note.offset * frame_rate_hz)))
        if end_idx <= start_idx:
            continue
        p = np.float32(note.pitch_midi)
        conf = np.float32(note.confidence)
        for idx in range(start_idx, end_idx):
            if np.isnan(pitch[idx]):
                pitch[idx] = p
                voicing[idx] = conf
            elif skyline and p > pitch[idx]:
                pitch[idx] = p
                voicing[idx] = max(voicing[idx], conf)

    return MelodySequence(
        track_id=track_id,
        times=times,
        pitch_midi=pitch,
        voicing=voicing,
        duration=duration,
        frame_rate_hz=frame_rate_hz,
        notes=note_list,
        source_type=source_type,
    )


def _score_midi_instrument(inst: object, total_duration: float) -> float:
    """Heuristic score estimating how likely a MIDI track carries the lead melody."""
    # Typed via duck-typing so pretty_midi remains an optional runtime import
    if getattr(inst, "is_drum", False):
        return -1e9
    notes = getattr(inst, "notes", [])
    if len(notes) < 8:
        return -1e6

    pitches = np.array([n.pitch for n in notes], dtype=np.float32)
    onsets = np.array([n.start for n in notes], dtype=np.float32)
    offsets = np.array([n.end for n in notes], dtype=np.float32)

    mean_pitch = float(np.mean(pitches))
    pitch_std = float(np.std(pitches))

    # Penalize bass lines (too low) and flat drone tracks
    if mean_pitch < 48.0 or pitch_std < 1.0:
        return -1e3

    # Estimate monophony ratio: fraction of notes not starting simultaneously with another
    order = np.argsort(onsets)
    sorted_onsets = onsets[order]
    sorted_offsets = offsets[order]
    simultaneous = np.sum(np.diff(sorted_onsets) < 0.03)
    monophony_ratio = 1.0 - float(simultaneous) / max(1, len(notes))

    # Coverage across track duration
    active_span = float(np.max(sorted_offsets) - np.min(sorted_onsets))
    coverage = min(1.0, active_span / max(1.0, total_duration))

    # Melodic register sweet spot: MIDI 58 (A#3) to 82 (A#5)
    register_score = max(0.0, 1.0 - abs(mean_pitch - 69.0) / 24.0)

    # Track name & GM program hints
    name = str(getattr(inst, "name", "") or "").lower()
    program = int(getattr(inst, "program", 0))
    name_bonus = 0.0
    if any(h in name for h in _MELODY_NAME_HINTS):
        name_bonus += 2.5
    if any(h in name for h in _ACCOMP_NAME_HINTS):
        name_bonus -= 2.5
    program_bonus = 0.5 if program in _LEAD_PROGRAMS else 0.0

    # Unique pitch diversity (capped)
    diversity = min(1.0, len(np.unique(pitches)) / 12.0)

    return (
        2.0 * monophony_ratio
        + 1.5 * register_score
        + 1.2 * coverage
        + 0.8 * diversity
        + name_bonus
        + program_bonus
    )


def load_midi_melody(
    midi_path: str | Path,
    *,
    track_id: str | None = None,
    title: str | None = None,
    artist: str = "Unknown",
    frame_rate_hz: float = 20.0,
) -> tuple[MelodySequence, TrackMetadata]:
    """Load a MIDI file, select the best lead melody track, and convert to MelodySequence."""
    try:
        import pretty_midi
    except ImportError as exc:
        raise RuntimeError(
            "pretty_midi is required for MIDI ingestion. Install with `pip install pretty_midi`."
        ) from exc

    path = Path(midi_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"MIDI file not found: {path}")

    pm = pretty_midi.PrettyMIDI(str(path))
    total_duration = float(pm.get_end_time())
    tid = track_id or path.stem

    non_drum = [inst for inst in pm.instruments if not inst.is_drum and len(inst.notes) > 0]
    if not non_drum:
        raise ValueError(f"MIDI file contains no melodic (non-drum) notes: {path}")

    best_inst = max(non_drum, key=lambda inst: _score_midi_instrument(inst, total_duration))
    notes = [
        NoteEvent(
            onset=float(n.start),
            offset=float(n.end),
            pitch_midi=float(n.pitch),
            confidence=min(1.0, max(0.2, float(n.velocity) / 127.0)),
        )
        for n in best_inst.notes
        if n.end > n.start
    ]

    seq = notes_to_melody_sequence(
        notes,
        track_id=tid,
        frame_rate_hz=frame_rate_hz,
        duration=total_duration,
        source_type="midi",
        skyline=True,
    )
    meta = TrackMetadata(
        track_id=tid,
        title=title or path.stem,
        artist=artist,
        source_path=str(path),
        source_type="midi",
        duration=total_duration,
        extra={
            "selected_instrument": best_inst.name or f"program_{best_inst.program}",
            "midi_program": int(best_inst.program),
            "note_count": len(notes),
        },
    )
    return seq, meta
