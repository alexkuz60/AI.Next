from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import config
import libcore as lc

if TYPE_CHECKING:
    from pipeline import CoreResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS markers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    signature BLOB NOT NULL UNIQUE,
    c_prev INTEGER NOT NULL,
    c_cur INTEGER NOT NULL,
    c_next INTEGER NOT NULL,
    r_prev INTEGER NOT NULL,
    r_cur INTEGER NOT NULL,
    r_next INTEGER NOT NULL,
    first_seen_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS matrices (
    id INTEGER PRIMARY KEY,
    archive TEXT NOT NULL,
    archive_hash TEXT NOT NULL DEFAULT '',
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    matrix_size INTEGER NOT NULL,
    max_nums INTEGER NOT NULL,
    win_track INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (archive, archive_hash, order_index, hist_back, matrix_size, max_nums)
);

CREATE TABLE IF NOT EXISTS matrix_markers (
    matrix_id INTEGER NOT NULL REFERENCES matrices(id) ON DELETE CASCADE,
    marker_id INTEGER NOT NULL REFERENCES markers(id),
    track INTEGER NOT NULL,
    zone_pos INTEGER NOT NULL,
    deep INTEGER NOT NULL,
    PRIMARY KEY (matrix_id, track, zone_pos)
);

CREATE INDEX IF NOT EXISTS idx_matrix_markers_marker
    ON matrix_markers(marker_id);
CREATE INDEX IF NOT EXISTS idx_matrix_markers_matrix_track
    ON matrix_markers(matrix_id, track);
CREATE INDEX IF NOT EXISTS idx_matrix_markers_deep
    ON matrix_markers(deep);

CREATE TABLE IF NOT EXISTS matrix_tracks (
    matrix_id INTEGER NOT NULL REFERENCES matrices(id) ON DELETE CASCADE,
    track INTEGER NOT NULL,
    chance REAL NOT NULL,
    max_deep INTEGER NOT NULL,
    is_winner INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (matrix_id, track)
);
"""


def marker_signature(matrix: np.ndarray) -> bytes:
    """Return a deterministic byte key for a 2x3 relation matrix."""
    arr = np.ascontiguousarray(matrix, dtype="<i4")
    if arr.shape != (2, 3):
        raise ValueError("Матрица отношений должна быть 2x3")
    return arr.tobytes()


def archive_digest(data: np.ndarray) -> str:
    """Return a stable content hash of an archive matrix."""
    arr = np.ascontiguousarray(data, dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


class MarkerStore:
    """SQLite-backed dictionary of unique markers and per-matrix marker tables."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else config.MARKERS_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()
        self._cache: dict[bytes, lc.MarkerRef] = {}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MarkerStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def resolve(self, matrix: np.ndarray) -> lc.MarkerRef:
        """Return the stable dictionary identity for a relation matrix."""
        signature = marker_signature(matrix)
        cached = self._cache.get(signature)
        if cached is not None:
            return cached

        values = [int(value) for value in np.asarray(matrix, dtype=int).ravel()]
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name FROM markers WHERE signature = ?", (signature,)
            ).fetchone()
            if row is None:
                next_id = int(
                    self._conn.execute(
                        "SELECT COALESCE(MAX(id), 0) + 1 FROM markers"
                    ).fetchone()[0]
                )
                ref = lc.MarkerRef(next_id, f"M{next_id - 1}")
                self._conn.execute(
                    """
                    INSERT INTO markers
                        (id, name, signature, c_prev, c_cur, c_next,
                         r_prev, r_cur, r_next)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ref.id, ref.name, signature, *values),
                )
                self._conn.commit()
            else:
                ref = lc.MarkerRef(int(row["id"]), str(row["name"]))

        self._cache[signature] = ref
        return ref

    def save_matrix(
        self,
        *,
        archive: str,
        order_index: int,
        hist_back: int,
        matrix_size: int,
        max_nums: int,
        win_track: int | None = None,
        archive_hash: str = "",
        occurrences: Iterable[lc.MarkerOccurrence] = (),
        track_stats: Sequence[tuple[int, float, int, int]] = (),
    ) -> int:
        """Insert or refresh one computed matrix and its marker table."""
        occurrence_rows = []
        for occ in occurrences:
            if occ.marker_id is None:
                raise ValueError("У вхождения маркера нет marker_id")
            occurrence_rows.append(
                (
                    int(occ.marker_id),
                    int(occ.track),
                    int(occ.zone_pos),
                    int(occ.deep),
                )
            )

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO matrices
                    (archive, archive_hash, order_index, hist_back,
                     matrix_size, max_nums, win_track)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(archive, archive_hash, order_index, hist_back,
                            matrix_size, max_nums)
                DO UPDATE SET win_track = excluded.win_track
                """,
                (
                    archive,
                    archive_hash,
                    int(order_index),
                    int(hist_back),
                    int(matrix_size),
                    int(max_nums),
                    None if win_track is None else int(win_track),
                ),
            )
            row = self._conn.execute(
                """
                SELECT id FROM matrices
                WHERE archive = ? AND archive_hash = ? AND order_index = ?
                  AND hist_back = ? AND matrix_size = ? AND max_nums = ?
                """,
                (
                    archive,
                    archive_hash,
                    int(order_index),
                    int(hist_back),
                    int(matrix_size),
                    int(max_nums),
                ),
            ).fetchone()
            matrix_id = int(row["id"])

            self._conn.execute(
                "DELETE FROM matrix_markers WHERE matrix_id = ?", (matrix_id,)
            )
            self._conn.execute(
                "DELETE FROM matrix_tracks WHERE matrix_id = ?", (matrix_id,)
            )
            self._conn.executemany(
                """
                INSERT INTO matrix_markers
                    (matrix_id, marker_id, track, zone_pos, deep)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(matrix_id, *values) for values in occurrence_rows],
            )
            self._conn.executemany(
                """
                INSERT INTO matrix_tracks
                    (matrix_id, track, chance, max_deep, is_winner)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (matrix_id, int(track), float(chance), int(max_deep), int(is_winner))
                    for track, chance, max_deep, is_winner in track_stats
                ],
            )
            self._conn.commit()
        return matrix_id

    def save_core(
        self,
        core: CoreResult,
        *,
        archive: str,
        order_index: int,
        hist_back: int,
        win_track: int | None = None,
        archive_hash: str = "",
    ) -> int:
        """Persist a ``CoreResult`` using this store as the marker dictionary."""
        occurrences = []
        for occ in core.marker_occurrences:
            marker_id = occ.marker_id
            if marker_id is None:
                marker_id = self.resolve(np.asarray(occ.matrix, dtype=int)).id
            occurrences.append(replace(occ, marker_id=marker_id))

        track_stats = [
            (
                track,
                chance,
                int(core.track_max_deep[track]),
                int(win_track == track + 1),
            )
            for track, chance in enumerate(core.chances)
        ]
        return self.save_matrix(
            archive=archive,
            archive_hash=archive_hash,
            order_index=order_index,
            hist_back=hist_back,
            matrix_size=int(core.matrix_size),
            max_nums=int(core.max_nums),
            win_track=win_track,
            occurrences=occurrences,
            track_stats=track_stats,
        )

    def marker_stats(self, group_by: str | None = None) -> pd.DataFrame:
        """Return per-marker occurrence and winner-track statistics."""
        group_expr = {
            None: None,
            "hist_back": "mx.hist_back",
            "order_index": "mx.order_index",
            "archive": "mx.archive",
            "deep": "mm.deep",
        }
        if group_by not in group_expr:
            raise ValueError(f"Неизвестная группировка: {group_by}")

        extra_select = ""
        extra_group = ""
        if group_by is not None:
            extra_select = f", {group_expr[group_by]} AS group_value"
            extra_group = f", {group_expr[group_by]}"

        query = f"""
            SELECT m.id AS marker_id,
                   m.name AS marker,
                   COUNT(*) AS occurrences,
                   COUNT(DISTINCT mm.matrix_id) AS matrices,
                   COUNT(DISTINCT mm.track) AS tracks,
                   SUM(CASE WHEN mt.is_winner = 1 THEN 1 ELSE 0 END)
                       AS winner_occurrences,
                   ROUND(
                       100.0 * SUM(CASE WHEN mt.is_winner = 1 THEN 1 ELSE 0 END)
                       / COUNT(*), 2
                   ) AS winner_share{extra_select}
            FROM markers AS m
            JOIN matrix_markers AS mm ON mm.marker_id = m.id
            JOIN matrices AS mx ON mx.id = mm.matrix_id
            LEFT JOIN matrix_tracks AS mt
                ON mt.matrix_id = mm.matrix_id AND mt.track = mm.track
            GROUP BY m.id, m.name{extra_group}
            ORDER BY winner_share DESC, occurrences DESC
        """
        with self._lock:
            rows = self._conn.execute(query).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def count_markers(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM markers").fetchone()[0])

    def count_matrices(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM matrices").fetchone()[0])
