"""Persistent storage (SQLite + FAISS) and batch corpus builders."""

from melody_matcher.indexing.builder import IndexStats, index_audio_directory, index_midi_directory
from melody_matcher.indexing.store import MelodyStore, WindowRecord
from melody_matcher.indexing.vector_index import VectorIndex

__all__ = [
    "IndexStats",
    "MelodyStore",
    "VectorIndex",
    "WindowRecord",
    "index_audio_directory",
    "index_midi_directory",
]
