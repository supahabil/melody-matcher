"""Contour cleaning (despiking, gap bridging, smoothing) and note segmentation."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from melody_matcher.config import ExtractionConfig
from melody_matcher.models import NoteEvent


def clean_pitch_contour(
    pitch_midi: np.ndarray,
    voicing: np.ndarray,
    *,
    frame_rate_hz: float = 20.0,
    config: ExtractionConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean a raw frame-level pitch contour (in fractional MIDI semitones).

    Steps:
      1. Mask low-confidence frames below `voicing_threshold` as NaN.
      2. Bridge very short unvoiced dropouts (<= `max_gap_bridge_sec`, e.g. consonants)
         via linear interpolation, while preserving genuine musical rests.
      3. Apply a short median filter over contiguous voiced regions to remove
         isolated octave jumps and pitch-tracker spikes without smearing transitions.
    """
    cfg = config or ExtractionConfig()
    pitch = np.asarray(pitch_midi, dtype=np.float32).copy()
    voic = np.asarray(voicing, dtype=np.float32).copy()

    valid = np.isfinite(pitch) & (voic >= cfg.voicing_threshold)
    pitch[~valid] = np.nan
    voic[~valid] = 0.0

    n = len(pitch)
    if n == 0 or not np.any(valid):
        return pitch, voic

    # Step 2: Bridge brief unvoiced gaps (<= max_gap_bridge_sec)
    max_gap_frames = max(0, round(cfg.max_gap_bridge_sec * frame_rate_hz))
    if max_gap_frames > 0:
        voiced_idx = np.flatnonzero(valid)
        for k in range(len(voiced_idx) - 1):
            left = int(voiced_idx[k])
            right = int(voiced_idx[k + 1])
            gap = right - left - 1
            # Only bridge if pitches across the gap are within an octave
            if 0 < gap <= max_gap_frames and abs(float(pitch[right] - pitch[left])) <= 12.0:
                interp = np.linspace(pitch[left], pitch[right], gap + 2, dtype=np.float32)[1:-1]
                pitch[left + 1 : right] = interp
                voic[left + 1 : right] = 0.5 * (voic[left] + voic[right])

    # Step 3: Median filter per contiguous voiced segment (avoids bleeding NaNs)
    ksize = int(cfg.median_filter_frames)
    if ksize >= 3 and ksize % 2 == 1:
        is_voiced = np.isfinite(pitch)
        padded = np.concatenate(([False], is_voiced, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            if e - s >= ksize:
                pitch[s:e] = median_filter(pitch[s:e], size=ksize, mode="nearest")

    return pitch, voic


def segment_contour_to_notes(
    times: np.ndarray,
    pitch_midi: np.ndarray,
    voicing: np.ndarray,
    *,
    config: ExtractionConfig | None = None,
) -> list[NoteEvent]:
    """Segment a cleaned pitch contour into discrete NoteEvents (useful for piano-roll UI)."""
    cfg = config or ExtractionConfig()
    n = len(times)
    if n == 0:
        return []

    dt = float(times[1] - times[0]) if n > 1 else (1.0 / cfg.contour_frame_rate_hz)
    raw_notes: list[NoteEvent] = []

    seg_start: int | None = None
    seg_pitches: list[float] = []
    seg_confs: list[float] = []

    def _flush(end_idx: int) -> None:
        nonlocal seg_start, seg_pitches, seg_confs
        if seg_start is None or not seg_pitches:
            return
        onset = float(times[seg_start])
        offset = float(times[end_idx - 1]) + dt
        if offset - onset >= cfg.min_note_duration_sec:
            raw_notes.append(
                NoteEvent(
                    onset=onset,
                    offset=offset,
                    pitch_midi=float(np.median(seg_pitches)),
                    confidence=float(np.mean(seg_confs)),
                )
            )
        seg_start = None
        seg_pitches = []
        seg_confs = []

    for i in range(n):
        p = float(pitch_midi[i])
        v = float(voicing[i])
        if not np.isfinite(p) or v <= 0.0:
            _flush(i)
            continue

        if seg_start is None:
            seg_start = i
            seg_pitches = [p]
            seg_confs = [v]
        else:
            ref_pitch = float(np.median(seg_pitches))
            if abs(p - ref_pitch) <= cfg.note_pitch_tolerance_semitones:
                seg_pitches.append(p)
                seg_confs.append(v)
            else:
                _flush(i)
                seg_start = i
                seg_pitches = [p]
                seg_confs = [v]

    _flush(n)

    # Merge adjacent notes of essentially identical pitch separated by a tiny gap
    if not raw_notes:
        return []

    merged: list[NoteEvent] = [raw_notes[0]]
    for note in raw_notes[1:]:
        prev = merged[-1]
        if (
            (note.onset - prev.offset) <= cfg.note_merge_gap_sec
            and abs(note.pitch_midi - prev.pitch_midi) <= cfg.note_pitch_tolerance_semitones
        ):
            total_dur = prev.duration + note.duration
            w_prev = prev.duration / max(1e-6, total_dur)
            w_curr = note.duration / max(1e-6, total_dur)
            merged[-1] = NoteEvent(
                onset=prev.onset,
                offset=note.offset,
                pitch_midi=w_prev * prev.pitch_midi + w_curr * note.pitch_midi,
                confidence=w_prev * prev.confidence + w_curr * note.confidence,
            )
        else:
            merged.append(note)

    return merged
