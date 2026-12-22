"""High-level MelodySearchEngine facade orchestrating indexing and hybrid two-stage search."""

from __future__ import annotations

from pathlib import Path
from typing import Self

import numpy as np

from melody_matcher.alignment.aligner import align_melodies
from melody_matcher.alignment.chroma_aligner import (
    ChromaAlignmentResult,
    align_chroma_sequences,
    retrieve_chroma_candidates,
)
from melody_matcher.alignment.retrieval import retrieve_candidates
from melody_matcher.alignment.scorer import (
    build_match_result,
    describe_key_offset,
    describe_tempo_ratio,
    format_timestamp,
)
from melody_matcher.config import EngineConfig
from melody_matcher.extraction.pitch_tracker import extract_melody_from_audio
from melody_matcher.filtering.cover_filter import is_same_song_or_cover
from melody_matcher.indexing.store import MelodyStore
from melody_matcher.indexing.vector_index import VectorIndex
from melody_matcher.ingestion.audio_loader import load_audio
from melody_matcher.ingestion.midi_loader import load_midi_melody
from melody_matcher.models import (
    AlignmentMode,
    CandidateRegion,
    MatchResult,
    MelodySequence,
    TrackMetadata,
)
from melody_matcher.representation.chroma import extract_chroma_windows
from melody_matcher.representation.windowing import extract_contour_windows


class MelodySearchEngine:
    """End-to-end melody indexing and key-/tempo-invariant subsequence search engine.

    Uses a dual-track representation:
      - Primary: 20 Hz predominant pitch contour (works across Audio, MIDI, and Mic/QbH).
      - Secondary (Audio <-> Audio): 10 Hz zero-mean sharpened CQT chroma (C1..C6)
        for polyphonic riffs, distorted guitars, basslines, and harmonic hooks.
    """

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
        self.chroma_faiss_path = self.index_dir / "chroma.faiss"

        self.store = MelodyStore(self.db_path)
        self.vector_index = VectorIndex.load(
            self.faiss_path,
            dim=self.config.representation.vector_dim,
            index_type=self.config.retrieval.faiss_index_type,
        )
        self.chroma_index = VectorIndex.load(
            self.chroma_faiss_path,
            dim=12 * self.config.representation.chroma_window_frames,
            index_type=self.config.retrieval.faiss_index_type,
        )

    def close(self) -> None:
        self.store.close()

    def save(self) -> None:
        """Persist vector indices to disk (SQLite commits automatically per track)."""
        self.vector_index.save(self.faiss_path)
        self.chroma_index.save(self.chroma_faiss_path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.save()
        self.close()

    # ------------------------------------------------------------------
    # Indexing API
    # ------------------------------------------------------------------

    def index_sequence(self, sequence: MelodySequence, metadata: TrackMetadata) -> int:
        """Index a pre-extracted MelodySequence into SQLite and FAISS (contour + optional chroma).

        Returns the number of contour windows added to the primary vector index.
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

        if sequence.chroma is not None:
            c_windows = extract_chroma_windows(
                sequence,
                config=self.config.representation,
                hop_sec=self.config.representation.chroma_index_hop_sec,
                tempo_scale=1.0,
            )
            if c_windows:
                c_start = self.store.next_chroma_vector_id()
                c_ids = self.store.upsert_chroma_windows(
                    track_id=metadata.track_id,
                    chroma_windows=c_windows,
                    start_vector_id=c_start,
                )
                c_mat = np.vstack([w.vector for w in c_windows]).astype(np.float32)
                self.chroma_index.add(c_mat, np.array(c_ids, dtype=np.int64))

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
        """Load an audio file or URL, extract its melody contour (+ chroma), and index it."""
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
        one_per_track: bool = True,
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
            one_per_track=one_per_track,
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
        one_per_track: bool = True,
    ) -> list[MatchResult]:
        """Run hybrid two-stage (Contour + optional Chroma) melody subsequence search."""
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

        contour_candidates = retrieve_candidates(
            query,
            self.vector_index,
            self.store,
            rep_config=self.config.representation,
            ret_config=self.config.retrieval,
            exclude_track_ids=effective_excluded,
        )

        use_chroma = query.chroma is not None and self.chroma_index.size > 0
        chroma_candidates: list[CandidateRegion] = (
            retrieve_chroma_candidates(
                query,
                self.chroma_index,
                self.store,
                rep_config=self.config.representation,
                ret_config=self.config.retrieval,
                exclude_track_ids=effective_excluded,
            )
            if use_chroma
            else []
        )

        merged_candidates = _merge_candidate_pools(contour_candidates, chroma_candidates)
        if not merged_candidates:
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

        for cand, source_tag in merged_candidates:
            loaded = track_cache.get(cand.track_id)
            if loaded is None:
                loaded = self.store.get_track(cand.track_id)
                if loaded is None:
                    continue
                track_cache[cand.track_id] = loaded

            meta, target_seq = loaded

            t_pad = max(
                pad,
                0.35 * q_total_span if effective_mode == AlignmentMode.SUBSEQUENCE_DTW else pad,
            )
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

            # 1. Contour Stage B alignment
            contour_key_hint = cand.estimated_key_offset if source_tag != "chroma" else None
            contour_path = align_melodies(
                query_slice,
                target_slice,
                mode=effective_mode,
                initial_key_offset=contour_key_hint,
                config=self.config.alignment,
            )
            contour_match = (
                build_match_result(
                    metadata=meta,
                    query=query_slice,
                    target=target_slice,
                    path=contour_path,
                    config=self.config.alignment,
                    include_aligned_contours=include_aligned_contours,
                )
                if contour_path is not None
                else None
            )

            # 2. Chroma Stage B alignment (when both query & target have chroma)
            chroma_res: ChromaAlignmentResult | None = None
            if (
                use_chroma
                and query_slice.chroma is not None
                and target_slice.chroma is not None
            ):
                chroma_key_hint = (
                    cand.estimated_key_offset
                    if source_tag == "chroma"
                    else (
                        contour_match.key_offset_semitones
                        if contour_match is not None
                        else None
                    )
                )
                chroma_res = align_chroma_sequences(
                    query_slice,
                    target_slice,
                    mode=effective_mode,
                    initial_key_offset=chroma_key_hint,
                    config=self.config.alignment,
                )

            fused = _fuse_contour_and_chroma(
                metadata=meta,
                query_slice=query_slice,
                target_slice=target_slice,
                contour_match=contour_match,
                chroma_res=chroma_res,
                include_aligned_contours=include_aligned_contours,
            )
            if fused is not None and fused.similarity_score >= min_score:
                results.append(fused)

        results.sort(key=lambda r: r.similarity_score, reverse=True)
        deduped: list[MatchResult] = []
        seen_tracks: set[str] = set()
        for res in results:
            if len(deduped) >= top_k:
                break
            if one_per_track and res.track_id in seen_tracks:
                continue
            if _is_duplicate_match(res, deduped):
                continue
            deduped.append(res)
            seen_tracks.add(res.track_id)
        return deduped


def _merge_candidate_pools(
    contour_cands: list[CandidateRegion],
    chroma_cands: list[CandidateRegion],
) -> list[tuple[CandidateRegion, str]]:
    """Combine Stage A candidates from contour and chroma indices without losing either signal."""
    merged: list[tuple[CandidateRegion, str]] = []
    # Interleave so both tracks get verified even if one pool is large
    for cand in chroma_cands:
        merged.append((cand, "chroma"))
    for cand in contour_cands:
        if any(_regions_overlap(cand, existing) for existing, _ in merged):
            # Keep contour candidate separately only if key estimate disagrees significantly
            same_region = [
                (ex, tag) for ex, tag in merged if _regions_overlap(cand, ex)
            ]
            if any(
                _mod12_key_diff(cand.estimated_key_offset, ex.estimated_key_offset) <= 1.5
                for ex, _ in same_region
            ):
                continue
        merged.append((cand, "contour"))
    return merged


def _fuse_contour_and_chroma(
    *,
    metadata: TrackMetadata,
    query_slice: MelodySequence,
    target_slice: MelodySequence,
    contour_match: MatchResult | None,
    chroma_res: ChromaAlignmentResult | None,
    include_aligned_contours: bool,
) -> MatchResult | None:
    """Fuse contour and chroma Stage B alignments with cross-track agreement boosting."""
    if contour_match is None and chroma_res is None:
        return None
    if chroma_res is None:
        return contour_match
    if contour_match is None:
        return _build_chroma_match_result(
            metadata=metadata,
            query_slice=query_slice,
            target_slice=target_slice,
            chroma_res=chroma_res,
            include_aligned_contours=include_aligned_contours,
        )

    s_mel = contour_match.similarity_score
    s_chr = chroma_res.similarity_score

    # Check if melody contour and harmonic chroma agree on key (mod 12) and matched time span
    key_agree = _mod12_key_diff(
        contour_match.key_offset_semitones, chroma_res.key_offset_semitones
    ) <= 1.5
    span_overlap = _span_overlap_ratio(
        contour_match.match_start_sec,
        contour_match.match_end_sec,
        chroma_res.match_start_sec,
        chroma_res.match_end_sec,
    )

    if key_agree and span_overlap >= 0.35 and s_mel >= 0.45 and s_chr >= 0.45:
        # Both melodic contour AND harmonic chroma strongly & independently confirm the match
        bonus = 0.08 * min(s_mel, s_chr)
        fused_score = float(
            np.clip(
                0.60 * max(s_mel, s_chr) + 0.40 * (0.5 * s_mel + 0.5 * s_chr) + bonus,
                0.0,
                1.0,
            )
        )
        if s_chr > s_mel + 0.12:
            res = _build_chroma_match_result(
                metadata=metadata,
                query_slice=query_slice,
                target_slice=target_slice,
                chroma_res=chroma_res,
                include_aligned_contours=include_aligned_contours,
            )
            res.similarity_score = fused_score
            res.explanation = (
                f"[Hybrid: Melody {s_mel*100:.0f}% + Harmony {s_chr*100:.0f}%] "
                + res.explanation
            )
            return res

        contour_match.similarity_score = fused_score
        contour_match.explanation = (
            f"[Hybrid: Melody {s_mel*100:.0f}% + Harmony {s_chr*100:.0f}%] "
            + contour_match.explanation
        )
        return contour_match

    # When one track dominates (e.g., solo guitar vs strings on contour, or distorted riff on chroma)
    if s_chr > s_mel:
        res = _build_chroma_match_result(
            metadata=metadata,
            query_slice=query_slice,
            target_slice=target_slice,
            chroma_res=chroma_res,
            include_aligned_contours=include_aligned_contours,
        )
        res.explanation = f"[Harmonic Riff] {res.explanation}"
        return res

    contour_match.explanation = f"[Melody Contour] {contour_match.explanation}"
    return contour_match


def _build_chroma_match_result(
    *,
    metadata: TrackMetadata,
    query_slice: MelodySequence,
    target_slice: MelodySequence,
    chroma_res: ChromaAlignmentResult,
    include_aligned_contours: bool,
) -> MatchResult:
    q_span = (
        f"{format_timestamp(chroma_res.query_start_sec)}–"
        f"{format_timestamp(chroma_res.query_end_sec)}"
    )
    m_span = (
        f"{format_timestamp(chroma_res.match_start_sec)}–"
        f"{format_timestamp(chroma_res.match_end_sec)}"
    )
    explanation = (
        f"Matched query {q_span} to track {m_span} | "
        f"Key: {describe_key_offset(chroma_res.key_offset_semitones)} | "
        f"Tempo: {describe_tempo_ratio(chroma_res.tempo_ratio)} | "
        f"Chroma cosine: {chroma_res.mean_cosine:.2f}"
    )

    # Populate pitch contour slices over the matched span so UI visualizations stay rich
    aq_t = aq_p = am_t = am_p = None
    if include_aligned_contours:
        q_sub = query_slice.slice_time(chroma_res.query_start_sec, chroma_res.query_end_sec)
        t_sub = target_slice.slice_time(chroma_res.match_start_sec, chroma_res.match_end_sec)
        aq_t, aq_p = q_sub.times.copy(), q_sub.pitch_midi.copy()
        am_t, am_p = t_sub.times.copy(), t_sub.pitch_midi.copy()

    return MatchResult(
        track_id=metadata.track_id,
        title=metadata.title,
        artist=metadata.artist,
        source_path=metadata.source_path,
        source_type=metadata.source_type,
        similarity_score=chroma_res.similarity_score,
        query_start_sec=chroma_res.query_start_sec,
        query_end_sec=chroma_res.query_end_sec,
        match_start_sec=chroma_res.match_start_sec,
        match_end_sec=chroma_res.match_end_sec,
        key_offset_semitones=chroma_res.key_offset_semitones,
        tempo_ratio=chroma_res.tempo_ratio,
        pitch_mae_semitones=max(0.0, (1.0 - chroma_res.mean_cosine) * 2.0),
        explanation=explanation,
        alignment_mode=chroma_res.mode,
        aligned_query_times=aq_t,
        aligned_query_pitch=aq_p,
        aligned_match_times=am_t,
        aligned_match_pitch=am_p,
    )


def _mod12_key_diff(k1: float, k2: float) -> float:
    d = abs((k1 - k2) % 12.0)
    return min(d, 12.0 - d)


def _span_overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = min(a1, b1) - max(a0, b0)
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, min(a1 - a0, b1 - b0))


def _regions_overlap(a: CandidateRegion, b: CandidateRegion) -> bool:
    if a.track_id != b.track_id:
        return False
    return _span_overlap_ratio(a.match_start_sec, a.match_end_sec, b.match_start_sec, b.match_end_sec) >= 0.45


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
