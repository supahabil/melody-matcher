"""Batch corpus indexing utilities for MIDI datasets (e.g., Lakh MIDI) and audio folders."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from melody_matcher.engine import MelodySearchEngine

logger = logging.getLogger(__name__)

_MIDI_EXTS = {".mid", ".midi"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


@dataclass(slots=True)
class IndexStats:
    """Summary returned after a batch indexing run."""

    total_files: int = 0
    indexed_tracks: int = 0
    skipped_tracks: int = 0
    failed_files: int = 0
    total_windows_added: int = 0


def index_midi_directory(
    engine: MelodySearchEngine,
    directory: str | Path,
    *,
    limit: int | None = None,
    skip_existing: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> IndexStats:
    """Recursively index all MIDI files under `directory` into `engine`."""
    root = Path(directory).expanduser().resolve()
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _MIDI_EXTS)
    if limit is not None:
        files = files[:limit]

    stats = IndexStats(total_files=len(files))
    for i, midi_path in enumerate(files, start=1):
        track_id = f"midi:{midi_path.relative_to(root).as_posix()}"
        if progress_callback is not None:
            progress_callback(i, stats.total_files, midi_path.name)
        if skip_existing and engine.store.has_track(track_id):
            stats.skipped_tracks += 1
            continue
        try:
            added = engine.index_midi_file(midi_path, track_id=track_id)
            stats.indexed_tracks += 1
            stats.total_windows_added += added
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to index MIDI %s: %s", midi_path, exc)
            stats.failed_files += 1

    engine.save()
    return stats


def index_audio_directory(
    engine: MelodySearchEngine,
    directory: str | Path,
    *,
    limit: int | None = None,
    skip_existing: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> IndexStats:
    """Recursively index all audio files under `directory` into `engine`."""
    root = Path(directory).expanduser().resolve()
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _AUDIO_EXTS)
    if limit is not None:
        files = files[:limit]

    stats = IndexStats(total_files=len(files))
    for i, audio_path in enumerate(files, start=1):
        track_id = f"audio:{audio_path.relative_to(root).as_posix()}"
        if progress_callback is not None:
            progress_callback(i, stats.total_files, audio_path.name)
        if skip_existing and engine.store.has_track(track_id):
            stats.skipped_tracks += 1
            continue
        try:
            added = engine.index_audio_file(audio_path, track_id=track_id)
            stats.indexed_tracks += 1
            stats.total_windows_added += added
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to index audio %s: %s", audio_path, exc)
            stats.failed_files += 1

    engine.save()
    return stats
