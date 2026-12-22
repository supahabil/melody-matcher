"""Command-line interface for indexing corpora and running melody queries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from melody_matcher.alignment.scorer import format_timestamp
from melody_matcher.engine import MelodySearchEngine
from melody_matcher.indexing.builder import index_audio_directory, index_midi_directory
from melody_matcher.models import AlignmentMode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="melody-matcher",
        description="Key- and tempo-invariant melodic subsequence search engine.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("./melody_index"),
        help="Directory holding the SQLite + FAISS index (default: ./melody_index)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_midi = sub.add_parser("index-midi", help="Batch-index a folder of MIDI files (e.g. Lakh MIDI)")
    p_midi.add_argument("directory", type=Path, help="Folder containing .mid/.midi files")
    p_midi.add_argument("--limit", type=int, default=None, help="Max files to index")

    p_audio = sub.add_parser("index-audio", help="Batch-index a folder of local audio files")
    p_audio.add_argument("directory", type=Path, help="Folder containing audio files")
    p_audio.add_argument("--limit", type=int, default=None, help="Max files to index")

    p_search = sub.add_parser("search", help="Search the index using an audio file or URL")
    p_search.add_argument("source", type=str, help="Local audio path or media URL")
    p_search.add_argument("--start", type=float, default=None, help="Start time in seconds")
    p_search.add_argument("--end", type=float, default=None, help="End time in seconds")
    p_search.add_argument("--top-k", type=int, default=10, help="Number of results to show")
    p_search.add_argument(
        "--mode",
        choices=["auto", "subsequence_dtw", "local_smith_waterman"],
        default="auto",
        help="Alignment mode",
    )
    p_search.add_argument(
        "--include-covers",
        action="store_true",
        help="Include covers/remasters of the same song (excluded by default)",
    )

    sub.add_parser("stats", help="Show index statistics")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    with MelodySearchEngine(args.index_dir) as engine:
        if args.command == "index-midi":
            stats = index_midi_directory(
                engine,
                args.directory,
                limit=args.limit,
                progress_callback=lambda i, n, name: print(f"[{i}/{n}] {name}", file=sys.stderr),
            )
            print(
                f"Indexed {stats.indexed_tracks}/{stats.total_files} MIDI tracks "
                f"({stats.total_windows_added} windows, {stats.failed_files} failed)."
            )
            return 0

        if args.command == "index-audio":
            stats = index_audio_directory(
                engine,
                args.directory,
                limit=args.limit,
                progress_callback=lambda i, n, name: print(f"[{i}/{n}] {name}", file=sys.stderr),
            )
            print(
                f"Indexed {stats.indexed_tracks}/{stats.total_files} audio tracks "
                f"({stats.total_windows_added} windows, {stats.failed_files} failed)."
            )
            return 0

        if args.command == "stats":
            print(f"Index dir:       {engine.index_dir}")
            print(f"Vector backend:  {engine.vector_index.backend_name}")
            print(f"Tracks:          {engine.store.count_tracks()}")
            print(f"Contour windows: {engine.store.count_windows()}")
            print(f"Chroma windows:  {engine.store.count_chroma_windows()}")
            return 0

        if args.command == "search":
            matches = engine.search_audio(
                args.source,
                start_sec=args.start,
                end_sec=args.end,
                top_k=args.top_k,
                alignment_mode=AlignmentMode(args.mode),
                exclude_covers=not args.include_covers,
            )
            if not matches:
                print("No melodic matches found above threshold.")
                return 0
            for rank, m in enumerate(matches, start=1):
                print(
                    f"#{rank} [{m.similarity_score * 100:5.1f}%] {m.title} — {m.artist}\n"
                    f"    Query {format_timestamp(m.query_start_sec)}–{format_timestamp(m.query_end_sec)} "
                    f"<-> Match {format_timestamp(m.match_start_sec)}–{format_timestamp(m.match_end_sec)}\n"
                    f"    {m.explanation}"
                )
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
