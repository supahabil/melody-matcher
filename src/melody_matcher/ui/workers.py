"""Background QThread workers so DSP extraction, search, and indexing never freeze the UI."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from melody_matcher.config import EngineConfig
from melody_matcher.engine import MelodySearchEngine
from melody_matcher.extraction.pitch_tracker import extract_melody_from_audio
from melody_matcher.indexing.builder import IndexStats, index_audio_directory, index_midi_directory
from melody_matcher.ingestion.audio_loader import AudioData, load_audio
from melody_matcher.models import AlignmentMode, MatchResult


class LoadAudioWorker(QThread):
    """Loads a local audio file or YouTube/media URL in the background."""

    loaded = Signal(object)  # AudioData
    failed = Signal(str)

    def __init__(self, source: str, *, target_sr: int = 22_050) -> None:
        super().__init__()
        self.source = source
        self.target_sr = target_sr

    def run(self) -> None:
        try:
            audio = load_audio(self.source, target_sr=self.target_sr)
            self.loaded.emit(audio)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class SearchWorker(QThread):
    """Extracts the query contour/chroma and searches the FAISS + SQLite index."""

    status_changed = Signal(str)
    finished_search = Signal(object, list)  # (MelodySequence, list[MatchResult])
    failed = Signal(str)

    def __init__(
        self,
        *,
        index_dir: Path,
        audio: AudioData,
        start_sec: float | None,
        end_sec: float | None,
        alignment_mode: AlignmentMode,
        exclude_covers: bool,
        is_mic_query: bool = False,
        top_k: int = 12,
        min_score: float = 0.15,
        config: EngineConfig | None = None,
    ) -> None:
        super().__init__()
        self.index_dir = index_dir
        self.audio = audio
        self.start_sec = start_sec
        self.end_sec = end_sec
        self.alignment_mode = alignment_mode
        self.exclude_covers = exclude_covers
        self.is_mic_query = is_mic_query
        self.top_k = top_k
        self.min_score = min_score
        self.config = config or EngineConfig()

    def run(self) -> None:
        try:
            self.status_changed.emit("Extracting melody contour & harmonic features...")
            sr = self.audio.sample_rate
            samples = self.audio.samples
            offset = self.audio.offset_sec

            if self.start_sec is not None or self.end_sec is not None:
                s = max(0.0, self.start_sec or 0.0)
                e = min(self.audio.duration, self.end_sec if self.end_sec is not None else self.audio.duration)
                if e > s:
                    samples = samples[round(s * sr) : round(e * sr)]
                    offset = offset + s

            source_type = "mic" if self.is_mic_query else "audio"
            seq = extract_melody_from_audio(
                samples,
                sr,
                track_id="query",
                config=self.config.extraction,
                source_type=source_type,
                time_offset_sec=offset,
            )

            self.status_changed.emit("Searching FAISS index & aligning top candidates...")
            with MelodySearchEngine(self.index_dir, config=self.config) as engine:
                matches: list[MatchResult] = engine.search_sequence(
                    seq,
                    top_k=self.top_k,
                    min_score=self.min_score,
                    alignment_mode=self.alignment_mode,
                    exclude_covers=self.exclude_covers and not self.is_mic_query,
                    query_title=None if self.is_mic_query else self.audio.title,
                    include_aligned_contours=True,
                )

            self.finished_search.emit(seq, matches)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class BatchIndexWorker(QThread):
    """Indexes a directory of audio or MIDI files into the local FAISS + SQLite index."""

    progress = Signal(int, int, str)  # current, total, filename
    finished_indexing = Signal(object)  # IndexStats
    failed = Signal(str)

    def __init__(
        self,
        *,
        index_dir: Path,
        source_dir: Path,
        kind: str,  # "audio" | "midi"
        config: EngineConfig | None = None,
    ) -> None:
        super().__init__()
        self.index_dir = index_dir
        self.source_dir = source_dir
        self.kind = kind
        self.config = config or EngineConfig()

    def run(self) -> None:
        try:
            with MelodySearchEngine(self.index_dir, config=self.config) as engine:
                def _on_progress(i: int, n: int, name: str) -> None:
                    self.progress.emit(i, n, name)

                if self.kind == "midi":
                    stats: IndexStats = index_midi_directory(
                        engine, self.source_dir, progress_callback=_on_progress
                    )
                else:
                    stats = index_audio_directory(
                        engine, self.source_dir, progress_callback=_on_progress
                    )
            self.finished_indexing.emit(stats)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
