from __future__ import annotations

import sqlite3
import sys

import numpy as np
import pandas as pd

import analyze_markers
import callbacks
import collect_markers
import config
import libcore as lc
import libdatas as ld
import pipeline
from markers_store import MarkerStore, archive_digest
from state import FileEntry, FileStore, HistoryCache


def test_resolve_is_stable(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    first = store.resolve(lc.marker_key([1, 2, 3], [4, 5, 6], 1))
    second = store.resolve(lc.marker_key([1, 2, 3], [4, 5, 6], 1))
    other = store.resolve(lc.marker_key([1, 2, 3], [4, 5, 2], 1))

    assert first == second
    assert (first.id, first.name) == (1, "M0")
    assert (other.id, other.name) == (2, "M1")
    assert store.count_markers() == 2
    store.close()


def test_resolve_collapses_large_amplitudes(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    big = store.resolve(lc.marker_key([8, 12, 9], [-8, -12, -9], 3))
    small = store.resolve(lc.marker_key([6, 7, 6], [-6, -7, -6], 3))

    assert big == small
    assert store.count_markers() == 1
    store.close()


def test_schema_version_resets_old_database(tmp_path) -> None:
    path = tmp_path / "markers.db"
    store = MarkerStore(path)
    store.resolve(lc.marker_key([1, 2, 3], [4, 5, 6], 1))
    store.close()

    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()

    store = MarkerStore(path)
    assert store.count_markers() == 0
    store.close()


def test_schema_v4_has_dynamics_tables(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    assert store._conn.execute("PRAGMA user_version").fetchone()[0] == 4
    names = {
        str(row[0])
        for row in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    assert {
        "matrix_state",
        "targets",
        "mutations",
        "zones",
        "anchors",
        "feature_catalog",
    } <= names
    counts = store.dynamics_counts()
    assert counts["matrix_state"] == 0
    assert counts["feature_catalog"] >= 18
    store.close()


def test_save_dynamics_rows_and_targets(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    run_id = store.start_run(
        archive="4x20.csv",
        archive_hash="abc",
        order_index=0,
        hist_from=1,
        hist_to=10,
        matrix_size=240,
        max_nums=20,
        orders=4,
        window_policy="dense",
        feature_version="1.0",
        params_json='{"W": 240}',
    )
    run = store.runs_table(1).iloc[0]
    assert run["window_policy"] == "dense"
    assert run["feature_version"] == "1.0"
    assert run["params_json"] == '{"W": 240}'
    state = {
        "order_index": 0,
        "hist_back": 7,
        "matrix_size": 240,
        "entropy": 2.5,
        "herfindahl": 0.1,
        "top1_share": 0.2,
        "top3_share": 0.5,
        "top5_share": 0.7,
        "comochek_size": 12,
        "leader_gap": 0.03,
        "tie_flag": 1,
        "jaccard_1": 0.8,
        "jaccard_3": 0.5,
        "family_entropy": 1.2,
        "top_family_share": 0.3,
        "new_family_rate": 0.1,
        "wave_ac1": 0.9,
        "wave_smoothness": 0.4,
        "mutation_age": 3,
        "mutation_rate_m": 1.5,
        "relative_order_m": 0.75,
        "state_hash": "state-7",
        "chances": np.array([0.2, 0.8], dtype=np.float32),
    }
    assert store.save_matrix_states(run_id, [state]) == 1
    state["entropy"] = 2.0
    assert store.save_matrix_states(run_id, [state]) == 1
    loaded = store.load_matrix_states(run_id)
    assert store.count_matrix_states(run_id) == 1
    assert loaded.loc[0, "entropy"] == 2.0
    assert loaded.loc[0, "comochek_size"] == 12
    assert isinstance(loaded.loc[0, "chances"], bytes)

    assert store.save_targets(
        run_id,
        [
            {"order_index": 0, "hist_back": 7, "horizon": 1, "winner_track": 5},
            {"order_index": 0, "hist_back": 7, "horizon": 2, "winner_track": 8},
        ],
    ) == 2
    assert store.save_mutations(
        run_id,
        [
            {
                "order_index": 0,
                "hist_back": 7,
                "feature": "entropy",
                "delta": 0.4,
                "method": "mean_shift",
                "version": "1.0",
            }
        ],
    ) == 1
    assert store.save_zones(
        run_id,
        [
            {
                "order_index": 0,
                "entry_hist_back": 10,
                "exit_hist_back": 7,
                "duration": 4,
                "amplitude": 0.8,
                "threshold": 0.7,
                "min_duration": 3,
            }
        ],
    ) == 1
    assert store.save_anchors(
        run_id,
        [{"order_index": 0, "hist_back": 7, "reason": "test"}],
    ) == 1
    counts = store.dynamics_counts()
    assert counts["targets"] == 2
    assert counts["mutations"] == 1
    assert counts["zones"] == 1
    assert counts["anchors"] == 1
    assert len(store.load_targets(run_id)) == 2
    assert len(store.load_mutations(run_id)) == 1
    assert len(store.load_zones(run_id)) == 1

    store.clear_all()
    counts = store.dynamics_counts()
    assert counts["matrix_state"] == 0
    assert counts["targets"] == 0
    assert counts["mutations"] == 0
    assert counts["zones"] == 0
    assert counts["anchors"] == 0
    assert counts["feature_catalog"] >= 18
    store.close()


def test_clear_orphan_markers_keeps_matrix_markers(tmp_path, csv_4x20: np.ndarray) -> None:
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
    referenced = store.count_markers()
    store.resolve(lc.marker_key([8, 12, 9], [-8, -12, -9], 3))
    assert store.count_markers() == referenced + 1

    removed = store.clear_orphan_markers()

    assert removed == 1
    assert store.count_markers() == referenced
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


def test_history_cache_reuses_result(tmp_path, csv_4x20: np.ndarray) -> None:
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
    cache = HistoryCache()
    first = callbacks.handle_history(store, "all", 1, cache=cache)
    second = callbacks.handle_history(store, "all", 1, cache=cache)
    assert first is second
    assert len(cache) == 1
    store.close()


def test_history_cache_invalidated_by_new_matrix(
    tmp_path, csv_4x20: np.ndarray
) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    cache = HistoryCache()
    for hist_back in (1, 2):
        core = pipeline.compute_core(
            csv_4x20[hist_back : hist_back + 200, 0],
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
    first = callbacks.handle_history(store, "all", 1, cache=cache)
    second = callbacks.handle_history(store, "all", 1, cache=cache)
    assert first is second
    core = pipeline.compute_core(
        csv_4x20[3:203, 0], 200, 20, 0, 0, marker_resolver=store.resolve
    )
    store.save_core(
        core,
        archive="4x20.csv",
        archive_hash=archive_digest(csv_4x20),
        order_index=0,
        hist_back=3,
        win_track=ld.winnerTrack(csv_4x20, 3, 0),
    )
    third = callbacks.handle_history(store, "all", 1, cache=cache)
    assert third is not first
    assert store.count_matrices() == 3
    store.close()


def test_history_cache_key_follows_filters(tmp_path, csv_4x20: np.ndarray) -> None:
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
    cache = HistoryCache()
    callbacks.handle_history(store, "all", 1, cache=cache)
    callbacks.handle_history(store, "1", 1, cache=cache)
    callbacks.handle_history(store, "all", 2, cache=cache)
    assert len(cache) == 3
    store.close()


def test_history_cache_cleared_on_collect(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    file_store = FileStore()
    upload_id = file_store.put(
        FileEntry(filename="4x20.csv", data=csv_4x20, nums=20, orders=4)
    )
    cache = HistoryCache()
    callbacks.handle_history(store, "all", 1, cache=cache)
    assert len(cache) == 1
    callbacks.handle_collect(
        1,
        2,
        200,
        "1",
        {"upload_id": upload_id},
        file_store,
        store,
        1,
        cache,
    )
    assert len(cache) == 1
    assert store.count_matrices() == 2
    store.close()


def test_history_cache_cleared_on_clear_db(tmp_path, csv_4x20: np.ndarray) -> None:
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
    cache = HistoryCache()
    callbacks.handle_history(store, "all", 1, cache=cache)
    assert len(cache) == 1
    opened, children = callbacks.handle_clear_db(
        1, None, "id-but-clear-confirm", store, 1, cache
    )
    assert opened is False
    assert children
    assert store.count_matrices() == 0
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


def test_track_freq_class() -> None:
    assert lc.track_freq_class(0, 200) == "very_rare"
    assert lc.track_freq_class(100, 200) == "repeated"
    assert lc.track_freq_class(20, 200) == "very_frequent"
    assert lc.track_freq_class(10, 200) == "normal"
    assert lc.track_freq_class(6, 200) == "rare"
    assert lc.track_freq_class(4, 200) == "very_rare"


def test_winner_range_sorted() -> None:
    assert lc.winner_range(0, 20, 4, False) == (1, 20)
    assert lc.winner_range(0, 20, 4, True) == (1, 17)
    assert lc.winner_range(3, 20, 4, True) == (4, 20)


def test_winner_probabilities_sorted() -> None:
    probs = lc.winner_probabilities(0, 20, 4, True)
    assert abs(float(probs.sum()) - 1.0) < 1e-9
    assert probs[0] > probs[16]
    assert float(probs[17:].sum()) == 0.0
    uniform = lc.winner_probabilities(0, 20, 4, False)
    assert np.allclose(uniform, 1.0 / 20.0)


def test_marker_table_uses_exact_sorted_null() -> None:
    rows = []
    for track in range(0, 17):
        rows.append(
            {
                "matrix_id": 1,
                "marker_id": 1,
                "marker": "M0",
                "track": track,
                "zone_pos": 0,
                "deep": 1,
                "order_index": 0,
                "hist_back": 1,
                "matrix_size": 200,
                "max_nums": 20,
                "orders": 4,
                "sorted": 1,
                "deep_mode": 0,
                "archive": "a.csv",
                "is_winner": int(track == 0),
                "freq_class": "normal",
                "repeated": 0,
                "track_len": 10,
            }
        )
    table = analyze_markers.marker_table(pd.DataFrame(rows), 1)
    assert table.loc[0, "expected_share"] == 100.0
    assert table.loc[0, "winner_share"] == 100.0


def test_collect_records_run_and_sorted(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    run = collect_markers.collect_array_with_run(
        csv_4x20,
        "4x20.csv",
        0,
        3,
        1,
        200,
        store,
        sorted_flag=True,
        deep_mode=1,
        orders=4,
    )
    assert run.matrices_saved == 3
    assert run.duration_sec >= 0
    stats = store.run_stats()
    assert stats["runs"] == 1
    assert stats["last"]["sorted"] == 1
    assert stats["last"]["deep_mode"] == 1
    df = analyze_markers.load_occurrences(store)
    assert set(df["sorted"]) == {1}
    assert set(df["deep_mode"]) == {1}
    assert set(df["orders"]) == {4}
    store.close()


def test_collect_stride_skips_depths(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    run = collect_markers.collect_array_with_run(
        csv_4x20,
        "4x20.csv",
        0,
        20,
        1,
        4,
        store,
        stride=5,
    )
    assert run.matrices_saved == 4
    stats = store.run_stats()
    assert stats["last"]["stride"] == 5
    depths = [
        row[0]
        for row in store._conn.execute(
            "SELECT hist_back FROM matrices ORDER BY hist_back"
        )
    ]
    assert depths == [5, 10, 15, 20]
    store.close()


def test_collect_stride_anchors_on_hist_from(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    run = collect_markers.collect_array_with_run(
        csv_4x20,
        "4x20.csv",
        0,
        21,
        1,
        4,
        store,
        stride=5,
    )
    assert run.matrices_saved == 5
    depths = [
        row[0]
        for row in store._conn.execute(
            "SELECT hist_back FROM matrices ORDER BY hist_back DESC"
        )
    ]
    assert depths == [21, 16, 11, 6, 1]
    store.close()


def test_cli_clear_only_leaves_db_empty(
    tmp_path, csv_4x20: np.ndarray, monkeypatch
) -> None:
    db = tmp_path / "markers.db"
    store = MarkerStore(db)
    collect_markers.collect_array(csv_4x20, "4x20.csv", 0, 3, 1, 200, store)
    assert store.count_matrices() == 3
    store.close()

    monkeypatch.setattr(
        sys, "argv", ["collect_markers.py", "--db", str(db), "--clear-only"]
    )
    collect_markers.main()

    store = MarkerStore(db)
    assert store.count_matrices() == 0
    assert store.run_stats()["runs"] == 0
    store.close()


def test_cli_clear_then_collects(
    tmp_path, csv_4x20: np.ndarray, monkeypatch
) -> None:
    db = tmp_path / "markers.db"
    store = MarkerStore(db)
    collect_markers.collect_array(csv_4x20, "4x20.csv", 0, 3, 1, 200, store)
    store.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_markers.py",
            "--db",
            str(db),
            "--csv",
            str(config.DEFAULT_CSV),
            "--order",
            "1",
            "--hist-from",
            "4",
            "--hist-to",
            "1",
            "--matrix-size",
            "200",
            "--clear",
        ],
    )
    collect_markers.main()

    store = MarkerStore(db)
    assert store.count_matrices() == 4
    store.close()


def test_clusters_roundtrip(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    collect_markers.collect_array(csv_4x20, "4x20.csv", 0, 6, 1, 200, store)
    frame = pd.DataFrame(
        [
            {
                "family_key": "S|M|M|S|S|S|p1",
                "order_index": 0,
                "onset_hist_back": 5,
                "end_hist_back": 3,
                "duration": 3,
                "amplitude_pp": 42.5,
                "decay": "return",
                "matrix_id": 1,
            }
        ]
    )
    assert store.save_clusters(frame) == 1
    assert store.count_clusters() == 1
    table = store.clusters_table()
    assert table.iloc[0]["family_key"] == "S|M|M|S|S|S|p1"
    assert table.iloc[0]["order_num"] == 1
    store.clear_all()
    assert store.count_clusters() == 0
    store.close()


def test_clear_all(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    collect_markers.collect_array(csv_4x20, "4x20.csv", 0, 3, 1, 200, store)
    assert store.count_matrices() == 3
    store.clear_all()
    assert store.count_matrices() == 0
    assert store.count_markers() == 0
    assert store.run_stats()["runs"] == 0
    store.close()


def test_handle_clear_db(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    collect_markers.collect_array(csv_4x20, "4x20.csv", 0, 3, 1, 200, store)
    opened, children = callbacks.handle_clear_db(
        1, None, "id-but-clear-confirm", store, 1
    )
    assert opened is False
    assert children
    assert store.count_matrices() == 0
    store.close()


def test_freq_and_descriptive_tables(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    collect_markers.collect_array(csv_4x20, "4x20.csv", 0, 6, 1, 200, store)
    df = analyze_markers.load_occurrences(store)
    freq = analyze_markers.freq_table(df, 1)
    assert not freq.empty
    assert set(freq.columns) == {"order", "display_class", "matrices", "share"}
    table = analyze_markers.marker_table(df, 1)
    assert not table.empty
    assert "excess" in table.columns
    assert not {"p_value", "q_value", "z"} & set(table.columns)
    assert table["excess"].is_monotonic_decreasing
    store.close()


def test_collect_forward_range_includes_hist_to(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    data = np.arange(1, 21, dtype=int).reshape(10, 2)
    saved = collect_markers.collect_array(data, "10x2.csv", 0, 1, 4, 3, store)
    assert saved == 4
    depths = [
        int(row["hist_back"])
        for row in store._conn.execute(
            "SELECT hist_back FROM matrices ORDER BY hist_back"
        )
    ]
    assert depths == [1, 2, 3, 4]
    store.close()


def test_collect_stops_before_winner_row(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    data = np.arange(1, 21, dtype=int).reshape(10, 2)
    saved = collect_markers.collect_array(data, "10x2.csv", 0, 9, 1, 3, store)
    assert saved == 10 - 3 - 1
    depths = [
        int(row["hist_back"])
        for row in store._conn.execute(
            "SELECT hist_back FROM matrices ORDER BY hist_back"
        )
    ]
    assert depths == [1, 2, 3, 4, 5, 6]
    store.close()
