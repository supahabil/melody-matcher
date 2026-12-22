"""Central configuration dataclasses for the Melody Matcher pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ExtractionConfig:
    """DSP and pitch-contour extraction parameters."""

    audio_sample_rate: int = 22_050
    contour_frame_rate_hz: float = 20.0  # 50 ms frame step
    fmin_hz: float = 82.41  # E2 (low guitar string; avoids sub-bass/kick-drum lock)
    fmax_hz: float = 1046.50  # C6
    voicing_threshold: float = 0.25
    median_filter_frames: int = 3
    max_gap_bridge_sec: float = 0.20
    min_note_duration_sec: float = 0.06
    note_merge_gap_sec: float = 0.05
    note_pitch_tolerance_semitones: float = 0.65
    use_hpss_harmonic: bool = True
    use_vocal_separation: bool = False  # Opt-in for dense vocal mixes on CPU
    extract_chroma: bool = True
    chroma_frame_rate_hz: float = 10.0  # 100 ms frame step (C1..C6 sharpened chroma)
    chroma_fmin_hz: float = 32.703  # C1 (captures low bass riffs like Under Pressure)
    chroma_sharpen_power: float = 1.8


@dataclass(slots=True)
class RepresentationConfig:
    """Parameters for key- and tempo-invariant contour window encoding."""

    window_sec: float = 4.0
    index_hop_sec: float = 0.5
    query_hop_sec: float = 0.25
    vector_dim: int = 32
    min_voiced_ratio: float = 0.45
    min_pitch_std_semitones: float = 0.25
    # Geometric scale ladder covering ~0.70x to ~1.40x tempo ratios with <= 4% step error
    tempo_scales: tuple[float, ...] = (0.72, 0.80, 0.88, 0.94, 1.00, 1.07, 1.15, 1.24, 1.35)
    # Chroma FAISS window settings (12 pitch classes x 8 time steps = 96D)
    chroma_window_sec: float = 4.0
    chroma_index_hop_sec: float = 0.75
    chroma_query_hop_sec: float = 0.5
    chroma_window_frames: int = 8
    chroma_tempo_scales: tuple[float, ...] = (0.78, 0.88, 1.00, 1.12, 1.25)
    min_chroma_temporal_std: float = 0.12


@dataclass(slots=True)
class RetrievalConfig:
    """Stage A (FAISS + Hough diagonal voting) parameters."""

    faiss_index_type: str = "flat"  # "flat" | "hnsw" | "ivfpq"
    top_k_per_window: int = 30
    min_window_cosine: float = 0.68
    hough_offset_bin_sec: float = 1.5
    max_candidates: int = 40
    max_candidates_per_track: int = 3
    candidate_pad_sec: float = 4.0
    chroma_top_k_per_window: int = 30
    min_chroma_window_cosine: float = 0.28
    chroma_max_candidates: int = 35


@dataclass(slots=True)
class AlignmentConfig:
    """Stage B (Subsequence DTW & Local Smith-Waterman) parameters."""

    pitch_tolerance_semitones: float = 1.5
    max_frame_pitch_error: float = 6.0
    unvoiced_mismatch_cost: float = 2.0
    both_unvoiced_cost: float = 0.25
    sw_both_unvoiced_reward: float = 0.10
    sw_unvoiced_mismatch_penalty: float = -0.80
    sw_min_score: float = 12.0
    min_match_duration_sec: float = 2.0
    full_confidence_duration_sec: float = 8.5
    min_tempo_ratio: float = 0.55
    max_tempo_ratio: float = 1.85
    # Queries up to 30s (typical user-selected riff/chorus) use Subsequence DTW
    short_query_threshold_sec: float = 30.0
    chroma_delta_weight: float = 0.22
    chroma_sw_min_score: float = 8.0


@dataclass(slots=True)
class EngineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    representation: RepresentationConfig = field(default_factory=RepresentationConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
