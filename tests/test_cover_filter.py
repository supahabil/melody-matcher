"""Unit and integration tests for same-song and cover filtering."""

from __future__ import annotations

from pathlib import Path

from melody_matcher.engine import MelodySearchEngine
from melody_matcher.filtering.cover_filter import canonicalize_title, is_same_song_or_cover
from melody_matcher.ingestion.midi_loader import notes_to_melody_sequence
from melody_matcher.models import TrackMetadata
from tests.synthetic_helpers import make_note_sequence, transform_notes


def test_canonicalize_strips_cover_and_edition_noise() -> None:
    canon, tokens = canonicalize_title("Metallica - Enter Sandman, arr. Scott D. Davis [Halloween special]")
    assert canon == "enter sandman"
    assert tokens == {"enter", "sandman"}

    canon2, tokens2 = canonicalize_title("enter_sandman_piano_cover")
    assert canon2 == "enter sandman"
    assert tokens2 == {"enter", "sandman"}


def test_detects_covers_remasters_and_arrangements_of_same_song() -> None:
    assert is_same_song_or_cover(
        query_title="Enter Sandman (Remastered)",
        candidate_title="enter_sandman_piano_cover",
    )
    assert is_same_song_or_cover(
        query_title="metallica_enter_sandman",
        candidate_title="Enter Sandman Piano Cover",
    )
    assert is_same_song_or_cover(
        query_title="Enter Sandman",
        candidate_title="Metallica - Enter Sandman, arr. Scott D. Davis [Halloween special]",
    )
    assert is_same_song_or_cover(
        query_title="Yesterday",
        candidate_title="Yesterday (Acoustic Cover)",
    )


def test_does_not_filter_different_songs_by_same_artist() -> None:
    assert not is_same_song_or_cover(
        query_title="metallica_enter_sandman",
        candidate_title="metallica_master_of_puppets",
    )
    assert not is_same_song_or_cover(
        query_title="Enter Sandman",
        query_artist="Metallica",
        candidate_title="Master of Puppets",
        candidate_artist="Metallica",
    )
    assert not is_same_song_or_cover(
        query_title="Enter Sandman",
        candidate_title="Smoke on the Water",
    )


def test_engine_filters_covers_by_default_and_allows_opt_in(tmp_path: Path) -> None:
    """Engine must exclude same-song covers by default and surface *other* resembling songs."""
    motif = make_note_sequence(
        [
            (60, 0.5),
            (64, 0.5),
            (67, 0.7),
            (72, 0.6),
            (71, 0.4),
            (69, 0.6),
            (67, 0.5),
            (65, 0.5),
            (64, 0.5),
            (62, 0.5),
            (60, 0.7),
        ]
    )
    dur = max(n.offset for n in motif)

    seq_orig = notes_to_melody_sequence(motif, track_id="orig", duration=dur)
    seq_cover = notes_to_melody_sequence(
        transform_notes(motif, transpose_semitones=0.0, tempo_factor=1.0),
        track_id="piano_cover",
        duration=dur,
    )
    seq_other = notes_to_melody_sequence(
        transform_notes(motif, transpose_semitones=+3.0, tempo_factor=1.10),
        track_id="different_song",
        duration=dur / 1.10,
    )

    with MelodySearchEngine(tmp_path / "idx") as engine:
        engine.index_sequence(
            seq_orig,
            TrackMetadata(track_id="orig", title="Enter Sandman (Remastered)", artist="Metallica", duration=dur),
        )
        engine.index_sequence(
            seq_cover,
            TrackMetadata(track_id="piano_cover", title="Enter Sandman Piano Cover", artist="Scott D. Davis", duration=dur),
        )
        engine.index_sequence(
            seq_other,
            TrackMetadata(track_id="different_song", title="Tapping Into the Emotional Void", artist="Excel", duration=dur / 1.10),
        )

        # Default (exclude_covers=True): filters out both original AND piano cover, surfaces different song!
        filtered = engine.search_sequence(
            seq_orig,
            query_title="Enter Sandman",
            query_artist="Metallica",
            top_k=5,
        )
        assert [m.track_id for m in filtered] == ["different_song"]

        # Opt-in (exclude_covers=False): includes covers again
        unfiltered = engine.search_sequence(
            seq_orig,
            query_title="Enter Sandman",
            query_artist="Metallica",
            exclude_covers=False,
            top_k=5,
        )
        ids = {m.track_id for m in unfiltered}
        assert {"orig", "piano_cover", "different_song"}.issubset(ids)
