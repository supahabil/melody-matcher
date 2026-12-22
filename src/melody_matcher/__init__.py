"""Melody Matcher: Key- and tempo-invariant melodic subsequence matching engine."""

from melody_matcher.config import EngineConfig
from melody_matcher.engine import MelodySearchEngine
from melody_matcher.filtering import canonicalize_title, is_same_song_or_cover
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
    "canonicalize_title",
    "is_same_song_or_cover",
]
