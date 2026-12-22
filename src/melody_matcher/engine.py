"""High-level MelodySearchEngine facade orchestrating indexing and two-stage search."""

from __future__ import annotations

from pathlib import Path
from typing import Self

import numpy as np

from melody_matcher.alignment.aligner import align_melodies
from melody_matcher.alignment.retrieval import retrieve_candidates
from melody_matcher.alignment.scorer import build_match_result
from melody_matcher.config import EngineConfig
from melody_matcher.extraction.pitch_tracker import extract_melody_from_audio
from melody_matcher.filtering.cover_filter import is_same_song_or_cover
from melody_matcher.indexing.store import MelodyStore
from melody_matcher.indexing.vector_index import VectorIndex
from melody_matcher.ingestion.audio_loader import load_audio
from melody_matcher.ingestion.midi_loader import load_midi_melody
from melody_matcher.models import (
    AlignmentMode,
    MatchResult,
    MelodySequence,
    TrackMetadata,
)
from melody_matcher.representation.windowing import extract_contour_windows


class MelodySearchEngine:
    """End-to-end melody indexing and key-/tempo-invariant subsequence search engine."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        config: EngineConfig | None = None,
    ) -> None:
        self.index_dir = Path(index_dir).expanduser().resolve()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or EngineConfig()

        self.db_path = self.index_dir / "melody_store.sqlite3"
        self.faiss_path = self.index_dir / "contours.faiss"

        self.store = MelodyStore(self.db_path)
        self.vector_index = VectorIndex.load(
            self.faiss_path,
            dim=self.config.representation.vector_dim,
            index_type=self.config.retrieval.faiss_index_type,
        )

    def close(self) -> None:
        self.store.close()

    def save(self) -> None:
        """Persist the vector index to disk (SQLite commits automatically per track)."""
        self.vector_index.save(self.faiss_path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.save()
        self.close()

    # ------------------------------------------------------------------
    # Indexing API
    # ------------------------------------------------------------------

    def index_sequence(self, sequence: MelodySequence, metadata: TrackMetadata) -> int:
        """Index a pre-extracted MelodySequence into SQLite and FAISS.

        Returns the number of contour windows added to the vector index.
        """
        windows = extract_contour_windows(
            sequence,
            config=self.config.representation,
            hop_sec=self.config.representation.index_hop_sec,
            tempo_scale=1.0,
        )
        start_vid = self.store.next_vector_id()
        assigned_ids = self.store.upsert_track(
            metadata=metadata,
            sequence=sequence,
            windows=windows,
            start_vector_id=start_vid,
        )
        if windows:
            mat = np.vstack([w.vector for w in windows]).astype(np.float32)
            id_arr = np.array(assigned_ids, dtype=np.int64)
            self.vector_index.add(mat, id_arr)
        return len(windows)

    def index_audio_file(
        self,
        source: str | Path,
        *,
        track_id: str | None = None,
        title: str | None = None,
        artist: str = "Unknown",
        pitch_backend: str = "auto",
    ) -> int:
        """Load an audio file or URL, extract its melody contour, and index it."""
        audio = load_audio(source, target_sr=self.config.extraction.audio_sample_rate)
        tid = track_id or f"audio:{Path(audio.source_path).name}"
        seq = extract_melody_from_audio(
            audio.samples,
            audio.sample_rate,
            track_id=tid,
            config=self.config.extraction,
            backend=pitch_backend,
            source_type="audio",
        )
        meta = TrackMetadata(
            track_id=tid,
            title=title or audio.title,
            artist=artist,
            source_path=audio.source_path,
            source_type="audio",
            duration=audio.duration,
        )
        return self.index_sequence(seq, meta)

    def index_midi_file(
        self,
        midi_path: str | Path,
        *,
        track_id: str | None = None,
        title: str | None = None,
        artist: str = "Unknown",
    ) -> int:
        """Load a MIDI file, select its lead melody track, and index it."""
        seq, meta = load_midi_melody(
            midi_path,
            track_id=track_id,
            title=title,
            artist=artist,
            frame_rate_hz=self.config.extraction.contour_frame_rate_hz,
        )
        return self.index_sequence(seq, meta)

    # ------------------------------------------------------------------
    # Search API
    # ------------------------------------------------------------------

    def search_audio(
        self,
        source: str | Path,
        *,
        start_sec: float | None = None,
        end_sec: float | None = None,
        top_k: int = 10,
        min_score: float = 0.25,
        alignment_mode: AlignmentMode = AlignmentMode.AUTO,
        pitch_backend: str = "auto",
        exclude_track_ids: set[str] | None = None,
        exclude_covers: bool = True,
        query_title: str | None = None,
        query_artist: str | None = None,
        query_work_id: str | None = None,
    ) -> list[MatchResult]:
        """Search the index using an audio file or media URL, optionally sliced by timestamp.

        By default (`exclude_covers=True`), tracks detected as the same song, remasters,
        or covers/arrangements (e.g., piano/acoustic covers of the query song) are
        filtered out so results highlight *other* songs sharing the melody.
        """
        audio = load_audio(
            source,
            target_sr=self.config.extraction.audio_sample_rate,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        seq = extract_melody_from_audio(
            audio.samples,
            audio.sample_rate,
            track_id="query",
            config=self.config.extraction,
            backend=pitch_backend,
            source_type="audio",
            time_offset_sec=audio.offset_sec,
        )
        return self.search_sequence(
            seq,
            top_k=top_k,
            min_score=min_score,
            alignment_mode=alignment_mode,
            exclude_track_ids=exclude_track_ids,
            exclude_covers=exclude_covers,
            query_title=query_title if query_title is not None else audio.title,
            query_artist=query_artist,
            query_work_id=query_work_id,
        )

    def search_sequence(
        self,
        query: MelodySequence,
        *,
        top_k: int = 10,
        min_score: float = 0.25,
        alignment_mode: AlignmentMode = AlignmentMode.AUTO,
        exclude_track_ids: set[str] | None = None,
        exclude_covers: bool = True,
        query_title: str | None = None,
        query_artist: str | None = None,
        query_work_id: str | None = None,
        include_aligned_contours: bool = True,
    ) -> list[MatchResult]:
        """Run two-stage (FAISS + Hough -> Subsequence DTW / Smith-Waterman) melody search."""
        effective_excluded: set[str] = set(exclude_track_ids or set())
        if exclude_covers and (query_title or query_work_id):
            for track in self.store.list_tracks():
                cand_work_id = (
                    str(track.extra["work_id"]) if "work_id" in track.extra else None
                )
                if is_same_song_or_cover(
                    query_title=query_title,
                    candidate_title=track.title,
                    query_artist=query_artist,
                    candidate_artist=track.artist,
                    query_work_id=query_work_id,
                    candidate_work_id=cand_work_id,
                ):
                    effective_excluded.add(track.track_id)

        candidates = retrieve_candidates(
            query,
            self.vector_index,
            self.store,
            rep_config=self.config.representation,
            ret_config=self.config.retrieval,
            exclude_track_ids=effective_excluded,
        )
        if not candidates:
            return []

        pad = float(self.config.retrieval.candidate_pad_sec)
        q_total_span = (
            float(query.times[-1] - query.times[0]) if query.num_frames > 1 else query.duration
        )
        effective_mode = alignment_mode
        if effective_mode == AlignmentMode.AUTO:
            if q_total_span <= self.config.alignment.short_query_threshold_sec:
                effective_mode = AlignmentMode.SUBSEQUENCE_DTW
            else:
                effective_mode = AlignmentMode.LOCAL_SMITH_WATERMAN

        results: list[MatchResult] = []
        track_cache: dict[str, tuple[TrackMetadata, MelodySequence]] = {}

        for cand in candidates:
            loaded = track_cache.get(cand.track_id)
            if loaded is None:
                loaded = self.store.get_track(cand.track_id)
                if loaded is None:
                    continue
                track_cache[cand.track_id] = loaded

            meta, target_seq = loaded

            # Slice candidate target region with generous padding (preserving original timestamps)
            t_pad = max(pad, 0.35 * q_total_span if effective_mode == AlignmentMode.SUBSEQUENCE_DTW else pad)
            t_start = max(0.0, cand.match_start_sec - t_pad)
            t_end = min(
                max(target_seq.duration, float(target_seq.times[-1]) + 0.1),
                cand.match_end_sec + t_pad,
            )
            target_slice = target_seq.slice_time(t_start, t_end, reset_origin=False)

            if effective_mode == AlignmentMode.LOCAL_SMITH_WATERMAN:
                q_start = max(float(query.times[0]), cand.query_start_sec - pad)
                q_end = min(float(query.times[-1]) + 0.1, cand.query_end_sec + pad)
                query_slice = query.slice_time(q_start, q_end, reset_origin=False)
            else:
                query_slice = query

            path = align_melodies(
                query_slice,
                target_slice,
                mode=effective_mode,
                initial_key_offset=cand.estimated_key_offset,
                config=self.config.alignment,
            )
            if path is None:
                continue

            match = build_match_result(
                metadata=meta,
                query=query_slice,
                target=target_slice,
                path=path,
                config=self.config.alignment,
                include_aligned_contours=include_aligned_contours,
            )
            if match.similarity_score >= min_score:
                results.append(match)

        # Rank descending by similarity score and keep best match per track/region
        results.sort(key=lambda r: r.similarity_score, reverse=True)
        deduped: list[MatchResult] = []
        for res in results:
            if len(deduped) >= top_k:
                break
            if _is_duplicate_match(res, deduped):
                continue
            deduped.append(res)
        return deduped


def _is_duplicate_match(item: MatchResult, existing: list[MatchResult]) -> bool:
    span = max(1e-6, item.match_end_sec - item.match_start_sec)
    for other in existing:
        if other.track_id != item.track_id:
            continue
        inter = min(item.match_end_sec, other.match_end_sec) - max(
            item.match_start_sec, other.match_start_sec
        )
        if inter > 0.0:
            other_span = max(1e-6, other.match_end_sec - other.match_start_sec)
            if inter / min(span, other_span) >= 0.45:
                return True
    return False
