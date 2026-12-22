# Melody Matcher — Roadmap & Planned Features

## Completed
- **Phase 1 — Architecture & Trade-offs:** Unified contour-first MIR pipeline design (Audio / MIDI / Mic).
- **Phase 2 & 2.5 — Hybrid Core Engine:**
  - Polyphonic CQT Harmonic-Salience + Viterbi predominant melody extraction (`salience`) + `pYIN` for solo vocals/mic.
  - Dual-track 20 Hz Contour + 10 Hz `C1–C6` zero-mean sharpened CQT Chroma with dual FAISS indices (`contours.faiss` + `chroma.faiss`) and SQLite persistence.
  - Two-stage retrieval (multi-scale / 12-shift FAISS + Hough diagonal voting) → exact local alignment (Subsequence DTW & Local Smith-Waterman) with octave-aware distance and explainable scoring.
  - Default same-song / cover filtering (`exclude_covers=True`) and per-track diversity.
- **Phase 3 — PySide6 Desktop Studio Application:**
  - Interactive `pyqtgraph` waveform with draggable `[start, end]` region selector, non-blocking `QThread` search & batch Audio/MIDI folder indexing, A/B segment playback, and default cover filtering.
  - **Melodic Note-Transfer Animation (`NoteTransferCanvas`):** 60-FPS animated transfer showing query melody notes lifting off the source song's album card, gliding while transposing vertically by `-key_offset` and scaling horizontally by `tempo_ratio`, and locking onto the matched song's notes with an emerald halo — plus a manual morph scrubber and aligned pitch-contour overlay tab.
  - **Mic / Sing-to-Search (`MicRecorder`):** Live `sounddevice` microphone capture with RMS meter and silence trimming routed straight into the `pYIN` → FAISS → Subsequence DTW pipeline.

## Planned Future Enhancements
- Real album-art fetching (embedded ID3/MP4 cover art & MusicBrainz Cover Art Archive) inside the Note-Transfer album cards.
- Optional Demucs/MDX-Net vocal-separation toggle in the UI for dense vocal choruses.
- Lakh MIDI (`LMD-matched`) one-click downloader & SoundFont MIDI preview playback.
