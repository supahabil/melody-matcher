"""Filtering utilities (e.g., excluding covers, remixes, and alternate versions of the same song)."""

from melody_matcher.filtering.cover_filter import (
    canonicalize_title,
    is_same_song_or_cover,
)

__all__ = [
    "canonicalize_title",
    "is_same_song_or_cover",
]
