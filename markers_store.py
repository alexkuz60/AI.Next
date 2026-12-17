from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import config
import libcore as lc

if TYPE_CHECKING:
    from pipeline import CoreResult

PROGNOSIS_COLUMNS = (
    "hist_back",
    "order",
    "track",
    "gap",
    "track_len",
    "freq_class",
    "repeated",
    "display_class",
)

SCHEMA_VERSION = 4

BULK_INDEXES = (
    "idx_matrix_markers_marker",
    "idx_matrix_markers_matrix_track",
    "idx_matrix_markers_deep",
    "idx_matrix_markers_parity",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    archive TEXT NOT NULL,
    archive_hash TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    order_index INTEGER NOT NULL,
    hist_from INTEGER NOT NULL,
    hist_to INTEGER NOT NULL,
    stride INTEGER NOT NULL DEFAULT 1,
    matrix_size INTEGER NOT NULL,
    max_nums INTEGER NOT NULL,
    orders INTEGER NOT NULL DEFAULT 0,
    sorted INTEGER NOT NULL DEFAULT 0,
    deep_mode INTEGER NOT NULL DEFAULT 0,
    window_policy TEXT NOT NULL DEFAULT 'package',
    feature_version TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    matrices_saved INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS markers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    signature BLOB NOT NULL UNIQUE,
    l_prev INTEGER NOT NULL,
    l_cur INTEGER NOT NULL,
    l_next INTEGER NOT NULL,
    w_prev INTEGER NOT NULL,
    w_cur INTEGER NOT NULL,
    w_next INTEGER NOT NULL,
    deep_parity INTEGER NOT NULL DEFAULT 0,
    first_seen_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS matrices (
    id INTEGER PRIMARY KEY,
    run_id INTEGER REFERENCES runs(id),
    archive TEXT NOT NULL,
    archive_hash TEXT NOT NULL DEFAULT '',
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    matrix_size INTEGER NOT NULL,
    max_nums INTEGER NOT NULL,
    orders INTEGER NOT NULL DEFAULT 0,
    sorted INTEGER NOT NULL DEFAULT 0,
    deep_mode INTEGER NOT NULL DEFAULT 0,
    win_track INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (archive, archive_hash, order_index, hist_back, matrix_size,
            max_nums, sorted, deep_mode)
);

CREATE TABLE IF NOT EXISTS matrix_markers (
    matrix_id INTEGER NOT NULL REFERENCES matrices(id) ON DELETE CASCADE,
    marker_id INTEGER NOT NULL REFERENCES markers(id),
    track INTEGER NOT NULL,
    zone_pos INTEGER NOT NULL,
    pair_role INTEGER NOT NULL DEFAULT 0,
    deep INTEGER NOT NULL,
    deep_parity INTEGER NOT NULL DEFAULT 0,
    step_len INTEGER NOT NULL DEFAULT 0,
    freq_class TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (matrix_id, track, zone_pos, pair_role)
);

CREATE INDEX IF NOT EXISTS idx_matrix_markers_marker
    ON matrix_markers(marker_id);
CREATE INDEX IF NOT EXISTS idx_matrix_markers_matrix_track
    ON matrix_markers(matrix_id, track);
CREATE INDEX IF NOT EXISTS idx_matrix_markers_deep
    ON matrix_markers(deep);
CREATE INDEX IF NOT EXISTS idx_matrix_markers_parity
    ON matrix_markers(deep_parity);

CREATE TABLE IF NOT EXISTS matrix_tracks (
    matrix_id INTEGER NOT NULL REFERENCES matrices(id) ON DELETE CASCADE,
    track INTEGER NOT NULL,
    chance REAL NOT NULL,
    max_deep INTEGER NOT NULL,
    is_winner INTEGER NOT NULL DEFAULT 0,
    freq_class TEXT NOT NULL DEFAULT '',
    repeated INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (matrix_id, track)
);

-- v1 stored a gap measured from the oldest appearance in the window.
DROP TABLE IF EXISTS prognosis;

CREATE TABLE IF NOT EXISTS prognosis_v2 (
    archive TEXT NOT NULL,
    archive_hash TEXT NOT NULL DEFAULT '',
    matrix_size INTEGER NOT NULL,
    sorted INTEGER NOT NULL DEFAULT 0,
    hist_back INTEGER NOT NULL,
    order_index INTEGER NOT NULL,
    track INTEGER NOT NULL,
    gap INTEGER NOT NULL,
    track_len INTEGER NOT NULL,
    freq_class TEXT NOT NULL DEFAULT '',
    repeated INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (archive, archive_hash, matrix_size, sorted,
                 hist_back, order_index)
);

CREATE INDEX IF NOT EXISTS idx_prognosis_v2_window
    ON prognosis_v2(archive, archive_hash, matrix_size, sorted, hist_back);

CREATE TABLE IF NOT EXISTS clusters (
    id INTEGER PRIMARY KEY,
    run_id INTEGER REFERENCES runs(id),
    family_key TEXT NOT NULL,
    order_index INTEGER NOT NULL,
    onset_hist_back INTEGER NOT NULL,
    end_hist_back INTEGER NOT NULL,
    duration INTEGER NOT NULL,
    amplitude_pp REAL NOT NULL,
    decay TEXT NOT NULL DEFAULT '',
    matrix_id INTEGER REFERENCES matrices(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_clusters_family
    ON clusters(family_key);
CREATE INDEX IF NOT EXISTS idx_clusters_order
    ON clusters(order_index, onset_hist_back);

-- ── v4: плотный ряд признаков и результаты динамики ───────────────────────

CREATE TABLE IF NOT EXISTS matrix_state (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    matrix_size INTEGER NOT NULL,
    entropy REAL,
    herfindahl REAL,
    top1_share REAL,
    top3_share REAL,
    top5_share REAL,
    comochek_size INTEGER NOT NULL DEFAULT 0,
    leader_gap REAL,
    tie_flag INTEGER NOT NULL DEFAULT 0,
    jaccard_1 REAL,
    jaccard_3 REAL,
    family_entropy REAL,
    top_family_share REAL,
    new_family_rate REAL,
    wave_ac1 REAL,
    wave_smoothness REAL,
    mutation_age INTEGER,
    mutation_rate_m REAL,
    relative_order_m REAL,
    state_hash TEXT NOT NULL,
    chances BLOB,
    PRIMARY KEY (run_id, order_index, hist_back, matrix_size)
);

CREATE INDEX IF NOT EXISTS idx_matrix_state_order_x
    ON matrix_state(run_id, order_index, hist_back);

CREATE TABLE IF NOT EXISTS targets (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    winner_track INTEGER NOT NULL,
    PRIMARY KEY (run_id, order_index, hist_back, horizon)
);

CREATE INDEX IF NOT EXISTS idx_targets_order_x
    ON targets(run_id, order_index, hist_back);

CREATE TABLE IF NOT EXISTS group_targets (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    tracks TEXT NOT NULL,
    PRIMARY KEY (run_id, order_index, hist_back, horizon)
);

CREATE INDEX IF NOT EXISTS idx_group_targets_order_x
    ON group_targets(run_id, order_index, hist_back);

CREATE TABLE IF NOT EXISTS mutations (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    feature TEXT NOT NULL,
    delta REAL NOT NULL,
    method TEXT NOT NULL,
    version TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_mutations_order_x
    ON mutations(run_id, order_index, hist_back);

CREATE TABLE IF NOT EXISTS zones (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    entry_hist_back INTEGER NOT NULL,
    exit_hist_back INTEGER,
    duration INTEGER NOT NULL,
    amplitude REAL,
    threshold REAL NOT NULL,
    min_duration INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_zones_order_x
    ON zones(run_id, order_index, entry_hist_back);

CREATE TABLE IF NOT EXISTS anchors (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, order_index, hist_back)
);

CREATE INDEX IF NOT EXISTS idx_anchors_order_x
    ON anchors(run_id, order_index, hist_back);

CREATE TABLE IF NOT EXISTS feature_catalog (
    name TEXT PRIMARY KEY,
    formula TEXT NOT NULL,
    version TEXT NOT NULL,
    unit TEXT NOT NULL DEFAULT ''
);

INSERT OR IGNORE INTO feature_catalog(name, formula, version, unit) VALUES
    ('entropy', 'negative sum p*log(p) / log(K)', '1.0', 'nats'),
    ('herfindahl', 'sum p^2', '1.0', 'share'),
    ('top1_share', 'sum of the largest score', '1.0', 'share'),
    ('top3_share', 'sum of three largest scores', '1.0', 'share'),
    ('top5_share', 'sum of five largest scores', '1.0', 'share'),
    ('comochek_size', 'count of tracks with score > 0', '1.0', 'tracks'),
    ('leader_gap', 'top positive score minus best distinct positive score', '1.0', 'score'),
    ('tie_flag', 'top positive score is shared by at least two tracks', '1.0', 'bool'),
    ('jaccard_1', 'Jaccard of positive top sets at x and x-1', '1.0', 'share'),
    ('jaccard_3', 'Jaccard of positive top sets at x and x-3', '1.0', 'share'),
    ('family_entropy', 'entropy of family shares', '1.0', 'nats'),
    ('top_family_share', 'largest family share', '1.0', 'share'),
    ('new_family_rate', 'new families in the last ten origins', '1.0', 'share'),
    ('wave_ac1', 'autocorrelation of the level wave at lag one', '1.0', 'coefficient'),
    ('wave_smoothness', 'mean absolute second difference of the level wave', '1.0', 'score'),
    ('mutation_age', 'origins since the last detected mutation', '1.0', 'origins'),
    ('mutation_rate_m', 'mutations per hundred origins in the last M', '1.0', 'rate'),
    ('relative_order_m', 'percentile of current orderliness among the last M mutations', '1.0', 'percentile');
"""


def marker_signature(key: lc.MarkerKey) -> bytes:
    """Return the deterministic byte key of a marker similarity key."""
    return key.signature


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
            self._reset_if_outdated()
            self._conn.executescript(SCHEMA)
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._conn.commit()
        self._cache: dict[bytes, lc.MarkerRef] = {}
        self._revision = 0

    @property
    def revision(self) -> int:
        """Monotonic token bumped on every write that changes history.

        Cached History bodies include this token, so a new matrix, cluster or
        database wipe invalidates them without callers remembering to clear
        the cache manually.
        """
        with self._lock:
            return self._revision

    def _bump_revision(self) -> None:
        self._revision += 1

    def _reset_if_outdated(self) -> None:
        """Drop every table when the file was written by another schema version.

        The marker database is a cache of collected runs, so a version bump
        rebuilds it from scratch instead of migrating column by column.
        """
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if version == SCHEMA_VERSION:
            return
        self._conn.execute("PRAGMA foreign_keys = OFF")
        for table in (
            "matrix_state",
            "targets",
            "group_targets",
            "mutations",
            "zones",
            "anchors",
            "feature_catalog",
            "clusters",
            "matrix_markers",
            "matrix_tracks",
            "matrices",
            "markers",
            "runs",
            "prognosis_v2",
            "prognosis",
        ):
            self._conn.execute(f"DROP TABLE IF EXISTS {table}")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MarkerStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def resolve(self, key: lc.MarkerKey) -> lc.MarkerRef:
        """Return the stable dictionary identity for a marker similarity key."""
        signature = marker_signature(key)
        cached = self._cache.get(signature)
        if cached is not None:
            return cached

        with self._lock:
            ref = self._resolve_locked(key, signature)
            self._conn.commit()
        return ref

    def _resolve_locked(
        self,
        key: lc.MarkerKey,
        signature: bytes | None = None,
        next_id: list[int] | None = None,
    ) -> lc.MarkerRef:
        """Resolve a key without committing, reusing a shared id counter.

        ``next_id`` is a one-element list so a batch insert can allocate ids
        without a ``MAX(id)`` query per new marker.
        """
        signature = signature or marker_signature(key)
        cached = self._cache.get(signature)
        if cached is not None:
            return cached

        row = self._conn.execute(
            "SELECT id, name FROM markers WHERE signature = ?", (signature,)
        ).fetchone()
        if row is None:
            if next_id is None:
                next_id = [
                    int(
                        self._conn.execute(
                            "SELECT COALESCE(MAX(id), 0) + 1 FROM markers"
                        ).fetchone()[0]
                    )
                ]
            ref = lc.MarkerRef(next_id[0], f"M{next_id[0] - 1}")
            next_id[0] += 1
            values = (*key.level, *key.wave, int(key.deep_parity))
            self._conn.execute(
                """
                INSERT INTO markers
                    (id, name, signature, l_prev, l_cur, l_next,
                     w_prev, w_cur, w_next, deep_parity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ref.id, ref.name, signature, *values),
            )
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
        track_stats: Sequence[tuple] = (),
        run_id: int | None = None,
        sorted_flag: bool = False,
        deep_mode: int = 0,
        orders: int = 0,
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
                    int(occ.pair_role),
                    int(occ.deep),
                    int(occ.deep_parity),
                    int(occ.step_len),
                    str(occ.freq_class),
                )
            )
        track_rows = _normalize_track_stats(track_stats)
        sorted_value = int(bool(sorted_flag))

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO matrices
                    (run_id, archive, archive_hash, order_index, hist_back,
                     matrix_size, max_nums, orders, sorted, deep_mode, win_track)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(archive, archive_hash, order_index, hist_back,
                            matrix_size, max_nums, sorted, deep_mode)
                DO UPDATE SET win_track = excluded.win_track,
                              run_id = excluded.run_id,
                              orders = excluded.orders
                """,
                (
                    None if run_id is None else int(run_id),
                    archive,
                    archive_hash,
                    int(order_index),
                    int(hist_back),
                    int(matrix_size),
                    int(max_nums),
                    int(orders),
                    sorted_value,
                    int(deep_mode),
                    None if win_track is None else int(win_track),
                ),
            )
            row = self._conn.execute(
                """
                SELECT id FROM matrices
                WHERE archive = ? AND archive_hash = ? AND order_index = ?
                  AND hist_back = ? AND matrix_size = ? AND max_nums = ?
                  AND sorted = ? AND deep_mode = ?
                """,
                (
                    archive,
                    archive_hash,
                    int(order_index),
                    int(hist_back),
                    int(matrix_size),
                    int(max_nums),
                    sorted_value,
                    int(deep_mode),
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
                    (matrix_id, marker_id, track, zone_pos, pair_role, deep,
                     deep_parity, step_len, freq_class)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(matrix_id, *values) for values in occurrence_rows],
            )
            self._conn.executemany(
                """
                INSERT INTO matrix_tracks
                    (matrix_id, track, chance, max_deep, is_winner,
                     freq_class, repeated)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [(matrix_id, *values) for values in track_rows],
            )
            self._conn.commit()
            self._bump_revision()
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
        run_id: int | None = None,
        sorted_flag: bool = False,
        deep_mode: int = 0,
        orders: int = 0,
        repeated_track: int | None = None,
    ) -> int:
        """Persist a ``CoreResult`` using this store as the marker dictionary."""
        occurrences = []
        for occ in core.marker_occurrences:
            marker_id = occ.marker_id
            if marker_id is None:
                key = occ.key or lc.marker_key_from_matrix(
                    occ.matrix, occ.deep_parity
                )
                marker_id = self.resolve(key).id
            occurrences.append(replace(occ, marker_id=marker_id))

        track_stats = []
        for track, chance in enumerate(core.chances):
            track_len = int(core.track_max_deep[track])
            track_stats.append(
                (
                    track,
                    chance,
                    track_len,
                    int(win_track == track + 1),
                    lc.track_freq_class(track_len, int(core.matrix_size)),
                    int(repeated_track is not None and track + 1 == int(repeated_track)),
                )
            )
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
            run_id=run_id,
            sorted_flag=sorted_flag,
            deep_mode=deep_mode,
            orders=orders,
        )

    def save_payloads(
        self,
        payloads: Iterable,
        *,
        archive: str,
        order_index: int,
        archive_hash: str = "",
        run_id: int | None = None,
        sorted_flag: bool = False,
        deep_mode: int = 0,
        orders: int = 0,
        bulk: bool = True,
    ) -> int:
        """Insert a whole package of matrices in one transaction.

        Each payload carries marker keys instead of database ids, so the writer
        resolves them once, inserts every matrix of the order and commits a
        single time.  With ``bulk`` the marker indexes are dropped for the load
        and recreated afterwards.
        """
        payloads = list(payloads)
        if not payloads:
            return 0
        sorted_value = int(bool(sorted_flag))
        with self._lock:
            if bulk:
                self._drop_bulk_indexes()
            try:
                next_id = [
                    int(
                        self._conn.execute(
                            "SELECT COALESCE(MAX(id), 0) + 1 FROM markers"
                        ).fetchone()[0]
                    )
                ]
                resolved = []
                for payload in payloads:
                    rows = []
                    for occ in payload.occurrences:
                        key, track, zone_pos, pair_role, deep, deep_parity, step_len, freq_class = occ
                        ref = self._resolve_locked(key, next_id=next_id)
                        rows.append(
                            (
                                ref.id,
                                int(track),
                                int(zone_pos),
                                int(pair_role),
                                int(deep),
                                int(deep_parity),
                                int(step_len),
                                str(freq_class),
                            )
                        )
                    resolved.append(rows)

                matrix_ids = []
                for payload in payloads:
                    row = self._conn.execute(
                        """
                        INSERT INTO matrices
                            (run_id, archive, archive_hash, order_index,
                             hist_back, matrix_size, max_nums, orders, sorted,
                             deep_mode, win_track)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(archive, archive_hash, order_index, hist_back,
                                    matrix_size, max_nums, sorted, deep_mode)
                        DO UPDATE SET win_track = excluded.win_track,
                                      run_id = excluded.run_id,
                                      orders = excluded.orders
                        RETURNING id
                        """,
                        (
                            None if run_id is None else int(run_id),
                            archive,
                            archive_hash,
                            int(order_index),
                            int(payload.hist_back),
                            int(payload.matrix_size),
                            int(payload.max_nums),
                            int(orders),
                            sorted_value,
                            int(deep_mode),
                            None
                            if payload.win_track is None
                            else int(payload.win_track),
                        ),
                    ).fetchone()
                    matrix_ids.append(int(row["id"]))

                self._conn.executemany(
                    "DELETE FROM matrix_markers WHERE matrix_id = ?",
                    [(matrix_id,) for matrix_id in matrix_ids],
                )
                self._conn.executemany(
                    "DELETE FROM matrix_tracks WHERE matrix_id = ?",
                    [(matrix_id,) for matrix_id in matrix_ids],
                )
                self._conn.executemany(
                    """
                    INSERT INTO matrix_markers
                        (matrix_id, marker_id, track, zone_pos, pair_role, deep,
                         deep_parity, step_len, freq_class)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (matrix_id, *values)
                        for matrix_id, rows in zip(matrix_ids, resolved, strict=True)
                        for values in rows
                    ],
                )
                self._conn.executemany(
                    """
                    INSERT INTO matrix_tracks
                        (matrix_id, track, chance, max_deep, is_winner,
                         freq_class, repeated)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (matrix_id, *values)
                        for matrix_id, payload in zip(matrix_ids, payloads, strict=True)
                        for values in _normalize_track_stats(payload.track_stats)
                    ],
                )
                self._conn.commit()
                self._bump_revision()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                if bulk:
                    self._create_bulk_indexes()
                    self._conn.commit()
        return len(payloads)

    def _drop_bulk_indexes(self) -> None:
        """Drop the marker indexes before a bulk load."""
        for name in BULK_INDEXES:
            self._conn.execute(f"DROP INDEX IF EXISTS {name}")

    def _create_bulk_indexes(self) -> None:
        """Recreate the marker indexes after a bulk load."""
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matrix_markers_marker"
            " ON matrix_markers(marker_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matrix_markers_matrix_track"
            " ON matrix_markers(matrix_id, track)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matrix_markers_deep"
            " ON matrix_markers(deep)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matrix_markers_parity"
            " ON matrix_markers(deep_parity)"
        )

    def start_run(
        self,
        *,
        archive: str,
        archive_hash: str = "",
        order_index: int,
        hist_from: int,
        hist_to: int,
        matrix_size: int,
        max_nums: int,
        orders: int = 0,
        sorted_flag: bool = False,
        deep_mode: int = 0,
        stride: int = 1,
        display_name: str | None = None,
        window_policy: str = "package",
        feature_version: str = "",
        params_json: str = "{}",
    ) -> int:
        """Open a collection run and return its id."""
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO runs
                    (archive, archive_hash, display_name, order_index,
                     hist_from, hist_to, matrix_size, max_nums, orders,
                     sorted, deep_mode, stride, window_policy, feature_version,
                     params_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    archive,
                    archive_hash,
                    display_name or archive,
                    int(order_index),
                    int(hist_from),
                    int(hist_to),
                    int(matrix_size),
                    int(max_nums),
                    int(orders),
                    int(bool(sorted_flag)),
                    int(deep_mode),
                    int(stride),
                    str(window_policy),
                    str(feature_version),
                    str(params_json),
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def finish_run(
        self, run_id: int, matrices_saved: int, duration_sec: float
    ) -> None:
        """Close a collection run with its totals."""
        with self._lock:
            self._conn.execute(
                """
                UPDATE runs
                SET matrices_saved = ?, duration_sec = ?,
                    finished_at = datetime('now')
                WHERE id = ?
                """,
                (int(matrices_saved), float(duration_sec), int(run_id)),
            )
            self._conn.commit()

    def run_stats(self) -> dict:
        """Return aggregate run timing and the most recent run."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS runs,
                       COALESCE(SUM(duration_sec), 0) AS total_sec,
                       COALESCE(MAX(duration_sec), 0) AS max_sec
                FROM runs
                """
            ).fetchone()
            last = self._conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return {
            "runs": int(row["runs"]),
            "total_sec": float(row["total_sec"]),
            "max_sec": float(row["max_sec"]),
            "last": dict(last) if last is not None else None,
        }

    def runs_table(self, limit: int = 20) -> pd.DataFrame:
        """Return recent collection runs as a DataFrame."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, archive, display_name, order_index + 1 AS order_num,
                       hist_from, hist_to, matrix_size, max_nums, orders,
                       sorted, deep_mode, stride, window_policy,
                       feature_version, params_json, matrices_saved,
                       duration_sec, started_at, finished_at
                FROM runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def clear_orphan_markers(self) -> int:
        """Delete markers that are not referenced by any matrix."""
        with self._lock:
            cursor = self._conn.execute(
                """
                DELETE FROM markers
                WHERE id NOT IN (SELECT DISTINCT marker_id FROM matrix_markers)
                """
            )
            self._conn.commit()
            self._cache.clear()
            self._bump_revision()
            return int(cursor.rowcount)

    def clear_all(self) -> None:
        """Delete every stored matrix, marker and run."""
        with self._lock:
            self._conn.execute("DELETE FROM matrix_state")
            self._conn.execute("DELETE FROM targets")
            self._conn.execute("DELETE FROM mutations")
            self._conn.execute("DELETE FROM zones")
            self._conn.execute("DELETE FROM anchors")
            self._conn.execute("DELETE FROM matrix_markers")
            self._conn.execute("DELETE FROM matrix_tracks")
            self._conn.execute("DELETE FROM matrices")
            self._conn.execute("DELETE FROM markers")
            self._conn.execute("DELETE FROM runs")
            self._conn.execute("DELETE FROM prognosis_v2")
            self._conn.execute("DELETE FROM clusters")
            self._conn.commit()
            self._cache.clear()
            self._bump_revision()

    def save_clusters(self, clusters: pd.DataFrame, run_id: int | None = None) -> int:
        """Replace stored clusters with the given detection result."""
        with self._lock:
            self._conn.execute("DELETE FROM clusters")
            if clusters is None or clusters.empty:
                self._conn.commit()
                self._bump_revision()
                return 0
            rows = [
                (
                    None if run_id is None else int(run_id),
                    str(row.family_key),
                    int(row.order_index),
                    int(row.onset_hist_back),
                    int(row.end_hist_back),
                    int(row.duration),
                    float(row.amplitude_pp),
                    str(row.decay),
                    int(row.matrix_id),
                )
                for row in clusters.itertuples(index=False)
            ]
            self._conn.executemany(
                """
                INSERT INTO clusters
                    (run_id, family_key, order_index, onset_hist_back,
                     end_hist_back, duration, amplitude_pp, decay, matrix_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            self._bump_revision()
            return len(rows)

    # ── v4: compact dynamics row ───────────────────────────────────────────

    def save_matrix_states(
        self,
        run_id: int,
        states: Iterable[Mapping[str, object]],
    ) -> int:
        """Insert or refresh compact ``matrix_state`` rows for one run.

        The caller provides feature values; this method only validates the
        key fields and serializes ``chances``.  It never stores a marker
        dictionary for every x: dense dynamics rows are deliberately compact.
        """
        rows = [self._matrix_state_row(int(run_id), state) for state in states]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO matrix_state
                    (run_id, order_index, hist_back, matrix_size, entropy,
                     herfindahl, top1_share, top3_share, top5_share,
                     comochek_size, leader_gap, tie_flag, jaccard_1, jaccard_3,
                     family_entropy, top_family_share, new_family_rate,
                     wave_ac1, wave_smoothness, mutation_age, mutation_rate_m,
                     relative_order_m, state_hash, chances)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, order_index, hist_back, matrix_size)
                DO UPDATE SET
                    entropy = excluded.entropy,
                    herfindahl = excluded.herfindahl,
                    top1_share = excluded.top1_share,
                    top3_share = excluded.top3_share,
                    top5_share = excluded.top5_share,
                    comochek_size = excluded.comochek_size,
                    leader_gap = excluded.leader_gap,
                    tie_flag = excluded.tie_flag,
                    jaccard_1 = excluded.jaccard_1,
                    jaccard_3 = excluded.jaccard_3,
                    family_entropy = excluded.family_entropy,
                    top_family_share = excluded.top_family_share,
                    new_family_rate = excluded.new_family_rate,
                    wave_ac1 = excluded.wave_ac1,
                    wave_smoothness = excluded.wave_smoothness,
                    mutation_age = excluded.mutation_age,
                    mutation_rate_m = excluded.mutation_rate_m,
                    relative_order_m = excluded.relative_order_m,
                    state_hash = excluded.state_hash,
                    chances = excluded.chances
                """,
                rows,
            )
            self._conn.commit()
            self._bump_revision()
        return len(rows)

    @staticmethod
    def _matrix_state_row(
        run_id: int,
        state: Mapping[str, object],
    ) -> tuple:
        def value(name: str):
            return state.get(name)

        def optional_float(name: str) -> float | None:
            raw = value(name)
            if raw is None:
                return None
            try:
                if pd.isna(raw):
                    return None
            except (TypeError, ValueError):
                pass
            return float(raw)

        def optional_int(name: str) -> int | None:
            raw = value(name)
            if raw is None:
                return None
            try:
                if pd.isna(raw):
                    return None
            except (TypeError, ValueError):
                pass
            return int(raw)

        chances = value("chances")
        if isinstance(chances, np.ndarray):
            chances = np.ascontiguousarray(chances, dtype=np.float32).tobytes()
        elif isinstance(chances, (list, tuple)):
            chances = np.asarray(chances, dtype=np.float32).tobytes()
        elif chances is not None and not isinstance(chances, (bytes, bytearray)):
            raise ValueError("chances должен быть bytes, list, tuple или ndarray")

        return (
            int(run_id),
            int(value("order_index")),
            int(value("hist_back")),
            int(value("matrix_size")),
            optional_float("entropy"),
            optional_float("herfindahl"),
            optional_float("top1_share"),
            optional_float("top3_share"),
            optional_float("top5_share"),
            int(value("comochek_size") or 0),
            optional_float("leader_gap"),
            int(value("tie_flag") or 0),
            optional_float("jaccard_1"),
            optional_float("jaccard_3"),
            optional_float("family_entropy"),
            optional_float("top_family_share"),
            optional_float("new_family_rate"),
            optional_float("wave_ac1"),
            optional_float("wave_smoothness"),
            optional_int("mutation_age"),
            optional_float("mutation_rate_m"),
            optional_float("relative_order_m"),
            str(value("state_hash") or ""),
            chances,
        )

    def load_matrix_states(
        self,
        run_id: int | None = None,
        order_index: int | None = None,
    ) -> pd.DataFrame:
        """Return compact state rows, ordered by order and history depth."""
        clauses: list[str] = []
        params: list[int] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(int(run_id))
        if order_index is not None:
            clauses.append("order_index = ?")
            params.append(int(order_index))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM matrix_state
                {where}
                ORDER BY order_index, hist_back DESC, matrix_size
                """,
                params,
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def _load_dynamics_rows(
        self,
        table: str,
        run_id: int | None = None,
        order_index: int | None = None,
        order_by: str = "order_index, hist_back DESC",
    ) -> pd.DataFrame:
        if table not in {"targets", "group_targets", "mutations", "zones", "anchors"}:
            raise ValueError(f"Неизвестная таблица: {table}")
        clauses: list[str] = []
        params: list[int] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(int(run_id))
        if order_index is not None:
            clauses.append("order_index = ?")
            params.append(int(order_index))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM {table} {where} ORDER BY {order_by}",
                params,
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def load_targets(
        self,
        run_id: int | None = None,
        order_index: int | None = None,
    ) -> pd.DataFrame:
        """Return evaluation targets (separate from features)."""
        return self._load_dynamics_rows(
            "targets", run_id, order_index, "order_index, hist_back DESC, horizon"
        )

    def load_mutations(
        self,
        run_id: int | None = None,
        order_index: int | None = None,
    ) -> pd.DataFrame:
        """Return detected change points."""
        return self._load_dynamics_rows("mutations", run_id, order_index)

    def load_zones(
        self,
        run_id: int | None = None,
        order_index: int | None = None,
    ) -> pd.DataFrame:
        """Return favorable-zone episodes."""
        return self._load_dynamics_rows(
            "zones", run_id, order_index, "order_index, entry_hist_back DESC"
        )

    def count_matrix_states(self, run_id: int | None = None) -> int:
        """Return the number of compact state rows."""
        with self._lock:
            if run_id is None:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM matrix_state"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM matrix_state WHERE run_id = ?",
                    (int(run_id),),
                ).fetchone()
        return int(row[0])

    def save_targets(
        self,
        run_id: int,
        targets: Iterable[Mapping[str, object]],
    ) -> int:
        """Insert or refresh evaluation targets, separate from features."""
        rows = [
            (
                int(run_id),
                int(target["order_index"]),
                int(target["hist_back"]),
                int(target["horizon"]),
                int(target["winner_track"]),
            )
            for target in targets
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO targets
                    (run_id, order_index, hist_back, horizon, winner_track)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, order_index, hist_back, horizon)
                DO UPDATE SET winner_track = excluded.winner_track
                """,
                rows,
            )
            self._conn.commit()
            self._bump_revision()
        return len(rows)

    def save_group_targets(
        self,
        run_id: int,
        targets: Iterable[Mapping[str, object]],
    ) -> int:
        """Insert or refresh whole-row targets of a group package."""
        rows = [
            (
                int(run_id),
                int(target["order_index"]),
                int(target["hist_back"]),
                int(target["horizon"]),
                json.dumps(
                    [int(track) for track in target["tracks"]],
                    ensure_ascii=False,
                ),
            )
            for target in targets
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO group_targets
                    (run_id, order_index, hist_back, horizon, tracks)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, order_index, hist_back, horizon)
                DO UPDATE SET tracks = excluded.tracks
                """,
                rows,
            )
            self._conn.commit()
            self._bump_revision()
        return len(rows)

    def load_group_targets(
        self,
        run_id: int | None = None,
        order_index: int | None = None,
    ) -> pd.DataFrame:
        """Return whole-row targets of group packages."""
        return self._load_dynamics_rows(
            "group_targets", run_id, order_index, "order_index, hist_back DESC, horizon"
        )

    def save_mutations(
        self,
        run_id: int,
        mutations: Iterable[Mapping[str, object]],
        *,
        replace: bool = False,
    ) -> int:
        """Append detected change points for a run."""
        rows = [
            (
                int(run_id),
                int(item["order_index"]),
                int(item["hist_back"]),
                str(item["feature"]),
                float(item["delta"]),
                str(item.get("method", "unknown")),
                str(item.get("version", "1.0")),
            )
            for item in mutations
        ]
        if not rows:
            if replace:
                with self._lock:
                    self._conn.execute(
                        "DELETE FROM mutations WHERE run_id = ?", (int(run_id),)
                    )
                    self._conn.commit()
                    self._bump_revision()
            return 0
        with self._lock:
            if replace:
                self._conn.execute(
                    "DELETE FROM mutations WHERE run_id = ?", (int(run_id),)
                )
            self._conn.executemany(
                """
                INSERT INTO mutations
                    (run_id, order_index, hist_back, feature, delta,
                     method, version)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            self._bump_revision()
        return len(rows)

    def save_zones(
        self,
        run_id: int,
        zones: Iterable[Mapping[str, object]],
        *,
        replace: bool = False,
    ) -> int:
        """Append detected favorable-zone episodes for a run."""
        rows = [
            (
                int(run_id),
                int(item["order_index"]),
                int(item["entry_hist_back"]),
                None
                if item.get("exit_hist_back") is None
                else int(item["exit_hist_back"]),
                int(item["duration"]),
                None if item.get("amplitude") is None else float(item["amplitude"]),
                float(item["threshold"]),
                int(item["min_duration"]),
            )
            for item in zones
        ]
        if not rows:
            if replace:
                with self._lock:
                    self._conn.execute(
                        "DELETE FROM zones WHERE run_id = ?", (int(run_id),)
                    )
                    self._conn.commit()
                    self._bump_revision()
            return 0
        with self._lock:
            if replace:
                self._conn.execute(
                    "DELETE FROM zones WHERE run_id = ?", (int(run_id),)
                )
            self._conn.executemany(
                """
                INSERT INTO zones
                    (run_id, order_index, entry_hist_back, exit_hist_back,
                     duration, amplitude, threshold, min_duration)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            self._bump_revision()
        return len(rows)

    def save_anchors(
        self,
        run_id: int,
        anchors: Iterable[Mapping[str, object]],
    ) -> int:
        """Insert or refresh independent evaluation anchors."""
        rows = [
            (
                int(run_id),
                int(item["order_index"]),
                int(item["hist_back"]),
                str(item.get("reason", "")),
            )
            for item in anchors
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO anchors
                    (run_id, order_index, hist_back, reason)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id, order_index, hist_back)
                DO UPDATE SET reason = excluded.reason
                """,
                rows,
            )
            self._conn.commit()
            self._bump_revision()
        return len(rows)

    def dynamics_counts(self) -> dict[str, int]:
        """Return row counts of the v4 tables."""
        names = ("matrix_state", "targets", "mutations", "zones", "anchors")
        with self._lock:
            counts = {
                name: int(
                    self._conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                )
                for name in names
            }
            counts["feature_catalog"] = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM feature_catalog"
                ).fetchone()[0]
            )
        return counts

    def clusters_table(self, limit: int = 200) -> pd.DataFrame:
        """Return stored clusters, newest onset first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, family_key, order_index + 1 AS order_num,
                       onset_hist_back, end_hist_back, duration, amplitude_pp,
                       decay, matrix_id
                FROM clusters
                ORDER BY order_index, onset_hist_back DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def matrices_frame(self) -> pd.DataFrame:
        """Return stored matrices with their winner track, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id AS matrix_id, order_index, hist_back, matrix_size,
                       max_nums, win_track
                FROM matrices
                ORDER BY order_index, hist_back DESC
                """
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def count_clusters(self) -> int:
        """Return the number of stored clusters."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM clusters").fetchone()
        return int(row[0])

    def save_prognosis(
        self,
        *,
        archive: str,
        archive_hash: str,
        matrix_size: int,
        sorted_flag: bool,
        series: pd.DataFrame,
    ) -> int:
        """Persist a winner-gap series so later runs reuse it."""
        if series is None or series.empty:
            return 0
        rows = [
            (
                archive,
                archive_hash,
                int(matrix_size),
                int(bool(sorted_flag)),
                int(row.hist_back),
                int(row.order) - 1,
                int(row.track),
                int(row.gap),
                int(row.track_len),
                str(row.freq_class),
                int(bool(row.repeated)),
            )
            for row in series.itertuples(index=False)
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO prognosis_v2
                    (archive, archive_hash, matrix_size, sorted, hist_back,
                     order_index, track, gap, track_len, freq_class, repeated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(archive, archive_hash, matrix_size, sorted,
                            hist_back, order_index)
                DO UPDATE SET track = excluded.track,
                              gap = excluded.gap,
                              track_len = excluded.track_len,
                              freq_class = excluded.freq_class,
                              repeated = excluded.repeated
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def load_prognosis(
        self,
        *,
        archive: str,
        archive_hash: str,
        matrix_size: int,
        sorted_flag: bool,
        hist_from: int,
        hist_to: int,
    ) -> pd.DataFrame:
        """Load a stored winner-gap window, empty when it is not collected yet."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT hist_back, order_index, track, gap, track_len,
                       freq_class, repeated
                FROM prognosis_v2
                WHERE archive = ? AND archive_hash = ? AND matrix_size = ?
                  AND sorted = ? AND hist_back BETWEEN ? AND ?
                ORDER BY hist_back, order_index
                """,
                (
                    archive,
                    archive_hash,
                    int(matrix_size),
                    int(bool(sorted_flag)),
                    int(hist_from),
                    int(hist_to),
                ),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=PROGNOSIS_COLUMNS)
        frame = pd.DataFrame([dict(row) for row in rows])
        frame["order"] = frame["order_index"] + 1
        frame["display_class"] = np.where(
            frame["repeated"] == 1, "repeated", frame["freq_class"]
        )
        return frame[list(PROGNOSIS_COLUMNS)]

    def prognosis_bounds(
        self,
        *,
        archive: str,
        archive_hash: str,
        matrix_size: int,
        sorted_flag: bool,
    ) -> tuple[int, int] | None:
        """Return the stored ``hist_back`` range for one archive window."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT MIN(hist_back) AS lo, MAX(hist_back) AS hi
                FROM prognosis_v2
                WHERE archive = ? AND archive_hash = ? AND matrix_size = ?
                  AND sorted = ?
                """,
                (archive, archive_hash, int(matrix_size), int(bool(sorted_flag))),
            ).fetchone()
        if row is None or row["lo"] is None:
            return None
        return int(row["lo"]), int(row["hi"])

    def marker_stats(self, group_by: str | None = None) -> pd.DataFrame:
        """Return per-marker occurrence and winner-track statistics."""
        group_expr = {
            None: None,
            "hist_back": "mx.hist_back",
            "order_index": "mx.order_index",
            "archive": "mx.archive",
            "deep": "mm.deep",
            "deep_parity": "mm.deep_parity",
            "pair_role": "mm.pair_role",
            "step_class": "mm.freq_class",
            "sorted": "mx.sorted",
            "deep_mode": "mx.deep_mode",
            "freq_class": "mt.freq_class",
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


def _normalize_track_stats(track_stats: Sequence[tuple]) -> list[tuple]:
    """Accept both legacy 4-tuples and full 6-tuples of track statistics."""
    rows = []
    for item in track_stats:
        if len(item) == 4:
            track, chance, max_deep, is_winner = item
            freq_class, repeated = "", 0
        else:
            track, chance, max_deep, is_winner, freq_class, repeated = item
        rows.append(
            (
                int(track),
                float(chance),
                int(max_deep),
                int(is_winner),
                str(freq_class),
                int(repeated),
            )
        )
    return rows
