"""Melody extraction, optional vocal/harmonic isolation, and contour cleaning."""

from melody_matcher.extraction.pitch_tracker import extract_melody_from_audio
from melody_matcher.extraction.postprocess import clean_pitch_contour, segment_contour_to_notes
from melody_matcher.extraction.separator import isolate_melodic_signal

__all__ = [
    "clean_pitch_contour",
    "extract_melody_from_audio",
    "isolate_melodic_signal",
    "segment_contour_to_notes",
]
