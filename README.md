# Melody Matcher (Phase 2 — Core Engine MVP)

Key- and tempo-invariant melodic subsequence matching engine built around a unified **continuous pitch contour** representation (`MelodySequence`).

## Architecture Overview

1. **Ingestion (`ingestion/`)**: Local audio (WAV/MP3/FLAC via `librosa`/`soundfile`), media URLs (`yt-dlp` + `ffmpeg` pre-slicing), and MIDI files (`pretty_midi` + automatic lead-melody track selection).
2. **Extraction (`extraction/`)**: Optional vocal/harmonic isolation, CPU-friendly pitch contour extraction (`pYIN` + optional `basic-pitch` ONNX), and contour post-processing (despiking, short-gap bridging, vibrato smoothing, note segmentation).
3. **Invariant Representation (`representation/`)**: Sliding mean-centered pitch contour windows ($L_2$-normalized) queried across a geometric tempo-scale ladder for simultaneous key and tempo invariance.
4. **Indexing (`indexing/`)**: Persistent SQLite metadata/contour store + FAISS inner-product vector index (`FlatIP` / `HNSW` / `IVF-PQ`) with a NumPy fallback.
5. **Alignment & Scoring (`alignment/`)**:
   - **Stage A**: Multi-scale FAISS retrieval + temporal Hough diagonal voting.
   - **Stage B**: Exact local alignment via Subsequence DTW (for short clips / future mic singing) or Local Smith-Waterman (for full-song motif discovery).
   - **Explanation**: Recovers exact timestamps in both tracks, key transposition (semitones + musical interval), and tempo ratio.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
