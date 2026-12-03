from __future__ import annotations

import numpy as np

import analyze_markers
import callbacks
import collect_markers
import config
import libdatas as ld
import pipeline
from markers_store import MarkerStore, archive_digest
from state import FileEntry, FileStore


def test_resolve_is_stable(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    first = store.resolve(matrix)
    second = store.resolve(matrix.copy())
    other = store.resolve(np.array([[1, 2, 3], [4, 5, 7]]))

    assert first == second
    assert (first.id, first.name) == (1, "M0")
    assert (other.id, other.name) == (2, "M1")
    assert store.count_markers() == 2
    store.close()


def test_save_core_links_markers_and_is_idempotent(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    core = pipeline.compute_core(
        csv_4x20[1:201, 0], 200, 20, 0, 0, marker_resolver=store.resolve
    )
    assert core.marker_occurrences
    assert all(occ.marker_id is not None for occ in core.marker_occurrences)

    kwargs = {
        "archive": "4x20.csv",
        "archive_hash": archive_digest(csv_4x20),
        "order_index": 0,
        "hist_back": 1,
        "win_track": ld.winnerTrack(csv_4x20, 1, 0),
    }
    matrix_id = store.save_core(core, **kwargs)
    assert store.save_core(core, **kwargs) == matrix_id
    assert store.count_matrices() == 1

    stats = store.marker_stats()
    assert not stats.empty
    assert int(stats["occurrences"].sum()) == len(core.marker_occurrences)
    assert set(stats.columns) >= {
        "marker_id",
        "marker",
        "occurrences",
        "matrices",
        "tracks",
        "winner_occurrences",
        "winner_share",
    }
    store.close()


def test_marker_stats_group_by_hist_back(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    for hist_back in (1, 2):
        core = pipeline.compute_core(
            csv_4x20[hist_back: hist_back + 200, 0],
            200,
            20,
            0,
            0,
            marker_resolver=store.resolve,
        )
        store.save_core(
            core,
            archive="4x20.csv",
            archive_hash=archive_digest(csv_4x20),
            order_index=0,
            hist_back=hist_back,
            win_track=ld.winnerTrack(csv_4x20, hist_back, 0),
        )

    stats = store.marker_stats(group_by="hist_back")
    assert "group_value" in stats.columns
    assert set(stats["group_value"]) == {1, 2}
    store.close()


def test_collect_saves_one_matrix_per_depth(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    saved = collect_markers.collect(
        config.DEFAULT_CSV, 1, 3, 1, 200, store
    )
    assert saved == 3
    assert store.count_matrices() == 3
    assert store.count_markers() > 0
    store.close()


def test_collect_array_matches_file_collect(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    saved = collect_markers.collect_array(
        csv_4x20, "4x20.csv", 0, 3, 1, 200, store
    )
    assert saved == 3
    assert store.count_matrices() == 3
    store.close()


def test_depth_table_buckets(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    for hist_back in range(1, 5):
        core = pipeline.compute_core(
            csv_4x20[hist_back: hist_back + 200, 0],
            200,
            20,
            0,
            0,
            marker_resolver=store.resolve,
        )
        store.save_core(
            core,
            archive="4x20.csv",
            archive_hash=archive_digest(csv_4x20),
            order_index=0,
            hist_back=hist_back,
            win_track=ld.winnerTrack(csv_4x20, hist_back, 0),
        )
    store.close()

    store = MarkerStore(tmp_path / "markers.db")
    df = analyze_markers.load_occurrences(store)
    store.close()
    marker_id = int(df["marker_id"].iloc[0])
    table = analyze_markers.depth_table(df, marker_id, bucket=2, min_matrices=1)
    assert not table.empty
    assert set(table.columns) >= {
        "bucket",
        "matrices",
        "winner_hits",
        "winner_share",
        "expected_share",
        "excess",
    }
    assert set(table["bucket"]) <= {0, 2, 4}


def test_handle_history_builds_content(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    core = pipeline.compute_core(
        csv_4x20[1:201, 0], 200, 20, 0, 0, marker_resolver=store.resolve
    )
    store.save_core(
        core,
        archive="4x20.csv",
        archive_hash=archive_digest(csv_4x20),
        order_index=0,
        hist_back=1,
        win_track=ld.winnerTrack(csv_4x20, 1, 0),
    )
    children = callbacks.handle_history(store, "all", 1)
    assert children
    store.close()


def test_handle_collect_writes_history(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    file_store = FileStore()
    upload_id = file_store.put(
        FileEntry(filename="4x20.csv", data=csv_4x20, nums=20, orders=4)
    )
    children, error_text, error_style = callbacks.handle_collect(
        1,
        3,
        200,
        "1",
        {"upload_id": upload_id},
        file_store,
        store,
    )
    assert children
    assert error_text == ""
    assert error_style == {"display": "none"}
    assert store.count_matrices() == 3
    store.close()
