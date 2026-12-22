"""SQLite metadata, compressed contour storage, and window-to-track lookup."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from melody_matcher.models import ChromaWindow, ContourWindow, MelodySequence, TrackMetadata


@dataclass(slots=True)
class WindowRecord:
    """Metadata for a single vector stored in the FAISS index."""

    vector_id: int
    track_id: str
    start_sec: float
    end_sec: float
    mean_pitch_midi: float


class MelodyStore:
    """SQLite-backed store for indexed tracks, MelodySequence blobs, and window records."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tracks (
                track_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                artist TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_type TEXT NOT NULL,
                duration REAL NOT NULL,
                extra_json TEXT NOT NULL,
                contour_blob BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS windows (
                vector_id INTEGER PRIMARY KEY,
                track_id TEXT NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                mean_pitch_midi REAL NOT NULL,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chroma_windows (
                vector_id INTEGER PRIMARY KEY,
                track_id TEXT NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_windows_track_id ON windows(track_id);
            CREATE INDEX IF NOT EXISTS idx_chroma_windows_track_id ON chroma_windows(track_id);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def next_vector_id(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(vector_id), -1) + 1 FROM windows").fetchone()
        return int(row[0])

    def next_chroma_vector_id(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(vector_id), -1) + 1 FROM chroma_windows"
        ).fetchone()
        return int(row[0])

    def upsert_chroma_windows(
        self,
        track_id: str,
        chroma_windows: list[ChromaWindow],
        start_vector_id: int,
    ) -> list[int]:
        """Store chroma window metadata rows and return assigned FAISS vector IDs."""
        assigned: list[int] = []
        rows = []
        for offset, win in enumerate(chroma_windows):
            vid = start_vector_id + offset
            assigned.append(vid)
            rows.append((vid, track_id, win.start_sec, win.end_sec))
        if rows:
            with self._conn:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO chroma_windows (
                        vector_id, track_id, start_sec, end_sec
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    rows,
                )
        return assigned

    def get_chroma_windows_by_ids(self, vector_ids: Iterable[int]) -> dict[int, WindowRecord]:
        """Batch-fetch chroma window metadata for a set of FAISS vector IDs."""
        unique_ids = sorted({int(v) for v in vector_ids if int(v) >= 0})
        if not unique_ids:
            return {}

        result: dict[int, WindowRecord] = {}
        chunk_size = 900
        for i in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT vector_id, track_id, start_sec, end_sec "
                f"FROM chroma_windows WHERE vector_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for row in rows:
                vid = int(row["vector_id"])
                result[vid] = WindowRecord(
                    vector_id=vid,
                    track_id=row["track_id"],
                    start_sec=float(row["start_sec"]),
                    end_sec=float(row["end_sec"]),
                    mean_pitch_midi=0.0,
                )
        return result

    def count_chroma_windows(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM chroma_windows").fetchone()
        return int(row[0])

    def has_track(self, track_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM tracks WHERE track_id = ? LIMIT 1", (track_id,)
        ).fetchone()
        return row is not None

    def upsert_track(
        self,
        metadata: TrackMetadata,
        sequence: MelodySequence,
        windows: list[ContourWindow],
        start_vector_id: int,
    ) -> list[int]:
        """Store or update a track and its associated window records."""
        blob = sequence.to_bytes()
        extra_json = json.dumps(metadata.extra, ensure_ascii=False)
        assigned_ids: list[int] = []

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tracks (
                    track_id, title, artist, source_path, source_type,
                    duration, extra_json, contour_blob
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    title=excluded.title,
                    artist=excluded.artist,
                    source_path=excluded.source_path,
                    source_type=excluded.source_type,
                    duration=excluded.duration,
                    extra_json=excluded.extra_json,
                    contour_blob=excluded.contour_blob
                """,
                (
                    metadata.track_id,
                    metadata.title,
                    metadata.artist,
                    metadata.source_path,
                    metadata.source_type,
                    float(metadata.duration or sequence.duration),
                    extra_json,
                    blob,
                ),
            )
            window_rows = []
            for offset, win in enumerate(windows):
                vid = start_vector_id + offset
                assigned_ids.append(vid)
                window_rows.append(
                    (vid, metadata.track_id, win.start_sec, win.end_sec, win.mean_pitch_midi)
                )
            if window_rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO windows (
                        vector_id, track_id, start_sec, end_sec, mean_pitch_midi
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    window_rows,
                )

        return assigned_ids

    def get_track(self, track_id: str) -> tuple[TrackMetadata, MelodySequence] | None:
        row = self._conn.execute(
            "SELECT * FROM tracks WHERE track_id = ?", (track_id,)
        ).fetchone()
        if row is None:
            return None
        meta = TrackMetadata(
            track_id=row["track_id"],
            title=row["title"],
            artist=row["artist"],
            source_path=row["source_path"],
            source_type=row["source_type"],
            duration=float(row["duration"]),
            extra=json.loads(row["extra_json"]),
        )
        seq = MelodySequence.from_bytes(
            row["contour_blob"],
            track_id=meta.track_id,
            source_type=meta.source_type,
        )
        return meta, seq

    def get_windows_by_ids(self, vector_ids: Iterable[int]) -> dict[int, WindowRecord]:
        """Batch-fetch window metadata for a set of FAISS vector IDs."""
        unique_ids = sorted({int(v) for v in vector_ids if int(v) >= 0})
        if not unique_ids:
            return {}

        result: dict[int, WindowRecord] = {}
        # Chunk to stay safely below SQLite's max host parameter limit
        chunk_size = 900
        for i in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT vector_id, track_id, start_sec, end_sec, mean_pitch_midi "
                f"FROM windows WHERE vector_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for row in rows:
                vid = int(row["vector_id"])
                result[vid] = WindowRecord(
                    vector_id=vid,
                    track_id=row["track_id"],
                    start_sec=float(row["start_sec"]),
                    end_sec=float(row["end_sec"]),
                    mean_pitch_midi=float(row["mean_pitch_midi"]),
                )
        return result

    def list_tracks(self) -> list[TrackMetadata]:
        rows = self._conn.execute(
            "SELECT track_id, title, artist, source_path, source_type, duration, extra_json "
            "FROM tracks ORDER BY title COLLATE NOCASE"
        ).fetchall()
        return [
            TrackMetadata(
                track_id=r["track_id"],
                title=r["title"],
                artist=r["artist"],
                source_path=r["source_path"],
                source_type=r["source_type"],
                duration=float(r["duration"]),
                extra=json.loads(r["extra_json"]),
            )
            for r in rows
        ]

    def count_tracks(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM tracks").fetchone()
        return int(row[0])

    def count_windows(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM windows").fetchone()
        return int(row[0])
