# Melody Matcher — Roadmap & Planned Features

## Completed
- **Phase 1 — Architecture & Trade-offs:** Unified contour-first MIR pipeline design (Audio / MIDI / Future Mic).
- **Phase 2 — Core Engine MVP:**
  - Polyphonic CQT Harmonic-Salience + Viterbi predominant melody extraction (`salience`) + `pYIN` for solo vocals/mic.
  - Key- and tempo-invariant sliding contour windows + SQLite & FAISS (`FlatIP` / `HNSW`) index.
  - Two-stage retrieval (multi-scale FAISS + Hough diagonal voting) → exact local alignment (Subsequence DTW & Local Smith-Waterman) with octave-aware distance and explainable scoring.
  - Same-song / cover filtering (`exclude_covers=True` by default) to exclude covers, remasters, and alternate arrangements of the query song when searching for *other* resembling songs.

## Planned — Phase 3: PySide6 Desktop Application
- Audio file / YouTube URL input bar with interactive waveform & draggable `[start, end]` region selection.
- Non-blocking background `QThread` indexing (local audio folders, Lakh MIDI dataset) and querying.
- Ranked results table with exact timestamps, key offset, tempo ratio, and toggleable **"Exclude Covers of Same Song"** filter (enabled by default).
- Synchronized audio/MIDI playback of both the query segment and the matched segment.

## Planned — Visual Feature: Melodic Note-Transfer Animation
- **Concept:** An interactive animated visualization (`QGraphicsView` / `QPropertyAnimation` / custom PySide6 canvas) showing the extracted melody notes **leaving the source song's album artwork / contour strip**, smoothly shifting vertically by `-key_offset_semitones` and scaling horizontally by `tempo_ratio`, and **landing directly onto the exact corresponding notes of the resembling song's matched section** (with optional synchronized playback of both segments).
- **Data Ready:** `MatchResult` already carries `aligned_query_times`, `aligned_query_pitch`, `aligned_match_times`, `aligned_match_pitch`, `key_offset_semitones`, and `tempo_ratio`, and `TrackMetadata.extra` can store album art paths/URLs and segmented `NoteEvent`s.

## Planned — Phase 4: Microphone / Sing-to-Search (Query-by-Humming)
- Live microphone recording (`sounddevice`) with voice activity detection (VAD) and real-time pitch contour preview.
- Routes directly into the existing `pYIN` monophonic extractor → multi-scale FAISS → octave-aware Subsequence DTW pipeline.
