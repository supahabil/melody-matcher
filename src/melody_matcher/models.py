"""Canonical data structures shared across ingestion, indexing, alignment, and UI."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class AlignmentMode(str, Enum):
    """Strategy for Stage B fine-grained subsequence alignment."""

    AUTO = "auto"
    SUBSEQUENCE_DTW = "subsequence_dtw"  # Aligns full (trimmed) query inside reference
    LOCAL_SMITH_WATERMAN = "local_smith_waterman"  # Finds shared local motif in both tracks


@dataclass(slots=True)
class NoteEvent:
    """Discrete melodic note derived from MIDI or segmented from an f0 contour."""

    onset: float
    offset: float
    pitch_midi: float
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.offset - self.onset)


@dataclass(slots=True)
class TrackMetadata:
    """Descriptive metadata stored alongside an indexed melody."""

    track_id: str
    title: str
    artist: str = "Unknown"
    source_path: str = ""
    source_type: str = "audio"  # "audio" | "midi" | "url" | "mic" | "synthetic"
    duration: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MelodySequence:
    """Canonical contour-first melody representation.

    Every source (audio file, URL, MIDI, microphone singing) compiles into this
    structure so retrieval, alignment, and UI visualization share one contract.
    """

    track_id: str
    times: np.ndarray  # shape (T,), float32, seconds
    pitch_midi: np.ndarray  # shape (T,), float32, fractional MIDI note (NaN where unvoiced)
    voicing: np.ndarray  # shape (T,), float32 in [0.0, 1.0]
    duration: float
    frame_rate_hz: float = 20.0
    notes: list[NoteEvent] = field(default_factory=list)
    source_type: str = "audio"
    # Optional Phase 2.5 sharpened zero-mean CQT chroma track (shape (12, T_c), float32)
    chroma: np.ndarray | None = None
    chroma_times: np.ndarray | None = None
    chroma_frame_rate_hz: float = 10.0

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float32)
        self.pitch_midi = np.asarray(self.pitch_midi, dtype=np.float32)
        self.voicing = np.asarray(self.voicing, dtype=np.float32)
        if not (len(self.times) == len(self.pitch_midi) == len(self.voicing)):
            raise ValueError(
                f"MelodySequence length mismatch: times={len(self.times)}, "
                f"pitch_midi={len(self.pitch_midi)}, voicing={len(self.voicing)}"
            )
        if self.chroma is not None:
            self.chroma = np.asarray(self.chroma, dtype=np.float32)
            if self.chroma.ndim != 2 or self.chroma.shape[0] != 12:
                raise ValueError(f"Expected chroma shape (12, T), got {self.chroma.shape}")
            if self.chroma_times is None:
                self.chroma_times = (
                    np.arange(self.chroma.shape[1], dtype=np.float32)
                    / np.float32(self.chroma_frame_rate_hz)
                )
            else:
                self.chroma_times = np.asarray(self.chroma_times, dtype=np.float32)

    @property
    def num_frames(self) -> int:
        return len(self.times)

    @property
    def voiced_mask(self) -> np.ndarray:
        return np.isfinite(self.pitch_midi) & (self.voicing > 0.0)

    def slice_time(self, start_sec: float, end_sec: float, *, reset_origin: bool = False) -> MelodySequence:
        """Return a time-sliced copy of the melody contour."""
        if self.num_frames == 0:
            return MelodySequence(
                track_id=self.track_id,
                times=np.zeros(0, dtype=np.float32),
                pitch_midi=np.zeros(0, dtype=np.float32),
                voicing=np.zeros(0, dtype=np.float32),
                duration=0.0,
                frame_rate_hz=self.frame_rate_hz,
                notes=[],
                source_type=self.source_type,
            )

        t_min = float(self.times[0])
        t_max = max(self.duration, float(self.times[-1]) + (1.0 / max(1.0, self.frame_rate_hz)))
        s = max(t_min, float(start_sec))
        e = min(t_max, float(end_sec))
        if e <= s:
            return MelodySequence(
                track_id=self.track_id,
                times=np.zeros(0, dtype=np.float32),
                pitch_midi=np.zeros(0, dtype=np.float32),
                voicing=np.zeros(0, dtype=np.float32),
                duration=0.0,
                frame_rate_hz=self.frame_rate_hz,
                notes=[],
                source_type=self.source_type,
            )

        mask = (self.times >= s - 1e-6) & (self.times <= e + 1e-6)
        times = self.times[mask].copy()
        pitch = self.pitch_midi[mask].copy()
        voicing = self.voicing[mask].copy()

        origin = s if reset_origin else 0.0
        if reset_origin and len(times) > 0:
            times = times - np.float32(origin)

        sliced_notes = [
            NoteEvent(
                onset=max(0.0, n.onset - origin),
                offset=max(0.0, min(e, n.offset) - origin),
                pitch_midi=n.pitch_midi,
                confidence=n.confidence,
            )
            for n in self.notes
            if n.offset > s and n.onset < e
        ]

        sliced_chroma: np.ndarray | None = None
        sliced_chroma_times: np.ndarray | None = None
        if self.chroma is not None and self.chroma_times is not None and self.chroma.shape[1] > 0:
            c_mask = (self.chroma_times >= s - 1e-6) & (self.chroma_times <= e + 1e-6)
            sliced_chroma = self.chroma[:, c_mask].copy()
            sliced_chroma_times = self.chroma_times[c_mask].copy()
            if reset_origin and sliced_chroma_times.size > 0:
                sliced_chroma_times = sliced_chroma_times - np.float32(origin)

        return MelodySequence(
            track_id=self.track_id,
            times=times,
            pitch_midi=pitch,
            voicing=voicing,
            duration=float(e - s),
            frame_rate_hz=self.frame_rate_hz,
            notes=sliced_notes,
            source_type=self.source_type,
            chroma=sliced_chroma,
            chroma_times=sliced_chroma_times,
            chroma_frame_rate_hz=self.chroma_frame_rate_hz,
        )

    def to_bytes(self) -> bytes:
        """Serialize arrays into a compact compressed NPZ blob for SQLite storage."""
        buf = io.BytesIO()
        note_arr = (
            np.array(
                [[n.onset, n.offset, n.pitch_midi, n.confidence] for n in self.notes],
                dtype=np.float32,
            )
            if self.notes
            else np.zeros((0, 4), dtype=np.float32)
        )
        payload: dict[str, np.ndarray] = {
            "times": self.times,
            "pitch_midi": self.pitch_midi,
            "voicing": self.voicing,
            "notes": note_arr,
            "meta": np.array(
                [self.duration, self.frame_rate_hz, self.chroma_frame_rate_hz],
                dtype=np.float64,
            ),
        }
        if self.chroma is not None and self.chroma_times is not None:
            payload["chroma"] = self.chroma
            payload["chroma_times"] = self.chroma_times
        np.savez_compressed(buf, **payload)
        return buf.getvalue()

    @classmethod
    def from_bytes(
        cls,
        blob: bytes,
        *,
        track_id: str,
        source_type: str = "audio",
    ) -> MelodySequence:
        """Deserialize a MelodySequence from a compressed NPZ blob."""
        with np.load(io.BytesIO(blob)) as data:
            times = data["times"]
            pitch_midi = data["pitch_midi"]
            voicing = data["voicing"]
            note_arr = data["notes"]
            meta = data["meta"]
            chroma = data["chroma"] if "chroma" in data.files else None
            chroma_times = data["chroma_times"] if "chroma_times" in data.files else None
        notes = [
            NoteEvent(
                onset=float(row[0]),
                offset=float(row[1]),
                pitch_midi=float(row[2]),
                confidence=float(row[3]),
            )
            for row in note_arr
        ]
        chroma_rate = float(meta[2]) if len(meta) >= 3 else 10.0
        return cls(
            track_id=track_id,
            times=times,
            pitch_midi=pitch_midi,
            voicing=voicing,
            duration=float(meta[0]),
            frame_rate_hz=float(meta[1]),
            notes=notes,
            source_type=source_type,
            chroma=chroma,
            chroma_times=chroma_times,
            chroma_frame_rate_hz=chroma_rate,
        )


@dataclass(slots=True)
class ContourWindow:
    """Key-invariant normalized pitch contour vector for a single sliding window."""

    track_id: str
    start_sec: float
    end_sec: float
    mean_pitch_midi: float
    vector: np.ndarray  # shape (D,), float32, L2-normalized


@dataclass(slots=True)
class ChromaWindow:
    """Flattened L2-normalized zero-mean sharpened chroma vector for a sliding window."""

    track_id: str
    start_sec: float
    end_sec: float
    vector: np.ndarray  # shape (12 * W,), float32, L2-normalized


@dataclass(slots=True)
class CandidateRegion:
    """Coarse candidate region returned by Stage A retrieval + Hough voting."""

    track_id: str
    query_start_sec: float
    query_end_sec: float
    match_start_sec: float
    match_end_sec: float
    estimated_tempo_ratio: float  # query_speed / match_speed (= match_span / query_span)
    estimated_key_offset: float  # median(query_pitch - match_pitch) in semitones
    vote_score: float
    vote_count: int


@dataclass(slots=True)
class AlignmentPath:
    """Detailed output of Stage B local alignment before/with scoring."""

    query_indices: np.ndarray  # shape (L,), int32 indices into query frames
    match_indices: np.ndarray  # shape (L,), int32 indices into target frames
    query_start_sec: float
    query_end_sec: float
    match_start_sec: float
    match_end_sec: float
    key_offset_semitones: float  # median(query_pitch - match_pitch)
    tempo_ratio: float  # match_span / query_span (= query_speed / match_speed)
    pitch_mae_semitones: float
    path_linearity: float
    voiced_agreement: float
    matched_voiced_duration_sec: float
    matched_pitch_std_semitones: float
    raw_score: float
    mode: AlignmentMode


@dataclass(slots=True)
class MatchResult:
    """Final ranked melodic match with timestamps, diagnostics, and explanation."""

    track_id: str
    title: str
    artist: str
    source_path: str
    source_type: str
    similarity_score: float  # 0.0 .. 1.0
    query_start_sec: float
    query_end_sec: float
    match_start_sec: float
    match_end_sec: float
    key_offset_semitones: float  # query_pitch - match_pitch
    tempo_ratio: float  # match_span / query_span (>1 means query is faster than match)
    pitch_mae_semitones: float
    explanation: str
    alignment_mode: AlignmentMode
    # Optional aligned contour points for Phase 3 PySide6 piano-roll overlay
    aligned_query_times: np.ndarray | None = None
    aligned_query_pitch: np.ndarray | None = None
    aligned_match_times: np.ndarray | None = None
    aligned_match_pitch: np.ndarray | None = None
