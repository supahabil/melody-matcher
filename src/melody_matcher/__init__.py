"""Melody Matcher: Key- and tempo-invariant melodic subsequence matching engine."""

from melody_matcher.config import EngineConfig
from melody_matcher.engine import MelodySearchEngine
from melody_matcher.models import (
    AlignmentMode,
    MatchResult,
    MelodySequence,
    NoteEvent,
    TrackMetadata,
)

__all__ = [
    "AlignmentMode",
    "EngineConfig",
    "MatchResult",
    "MelodySearchEngine",
    "MelodySequence",
    "NoteEvent",
    "TrackMetadata",
]
