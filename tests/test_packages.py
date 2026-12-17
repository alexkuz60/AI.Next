from __future__ import annotations

import numpy as np
import pytest

import collect_markers
import config
import packages
from markers_store import MarkerStore


def _occurrence_rows(store: MarkerStore) -> list[tuple]:
    with store._lock:
        rows = store._conn.execute(
            """
            SELECT mx.order_index, mx.hist_back, m.name, mm.track, mm.zone_pos,
                   mm.pair_role, mm.deep, mm.deep_parity, mm.step_len,
                   mm.freq_class
            FROM matrix_markers AS mm
            JOIN markers AS m ON m.id = mm.marker_id
            JOIN matrices AS mx ON mx.id = mm.matrix_id
            ORDER BY mx.order_index, mx.hist_back DESC, mm.track,
                     mm.zone_pos, mm.pair_role
            """
        ).fetchall()
    return [tuple(row) for row in rows]


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_package_matches_sequential(
    tmp_path, csv_4x20: np.ndarray, workers: int
) -> None:
    sequential = MarkerStore(tmp_path / "sequential.db")
    collect_markers.collect_array(csv_4x20, "4x20.csv", 0, 3, 1, 200, sequential)

    parallel = MarkerStore(tmp_path / "parallel.db")
    runs = packages.collect_package(
        csv_4x20, "4x20.csv", [0], 3, 1, 200, parallel, workers=workers
    )

    assert [run.matrices_saved for run in runs] == [3]
    assert parallel.count_matrices() == sequential.count_matrices()
    assert parallel.count_markers() == sequential.count_markers()
    assert _occurrence_rows(parallel) == _occurrence_rows(sequential)
    sequential.close()
    parallel.close()


def test_collect_package_group_matches_single_order(
    tmp_path, csv_4x20: np.ndarray
) -> None:
    store = MarkerStore(tmp_path / "group.db")
    runs = packages.collect_package(
        csv_4x20, "4x20.csv", [config.ALL_ORDERS], 3, 1, 200, store, workers=1
    )

    assert [run.order_index for run in runs] == [config.ALL_ORDERS]
    assert [run.matrices_saved for run in runs] == [3]
    assert store.count_matrices() == 3

    targets = store.load_group_targets(runs[0].run_id)
    assert len(targets) == 3
    assert set(targets["horizon"]) == {csv_4x20.shape[1]}

    expected = sum(
        len(set(int(value) for value in csv_4x20[hist_back - 1, :]))
        for hist_back in (3, 2, 1)
    )
    with store._lock:
        row = store._conn.execute(
            "SELECT COUNT(*) FROM matrix_tracks WHERE is_winner = 1"
        ).fetchone()
    assert int(row[0]) == expected
    store.close()


def test_collect_package_all_orders(tmp_path, csv_4x20: np.ndarray) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    runs = packages.collect_package(
        csv_4x20, "4x20.csv", [0, 1], 2, 1, 200, store, workers=2
    )

    assert [run.order_index for run in runs] == [0, 1]
    assert [run.matrices_saved for run in runs] == [2, 2]
    assert store.count_matrices() == 4
    assert store.run_stats()["runs"] == 2
    store.close()


def test_build_jobs_follows_stride_and_direction() -> None:
    down = packages.build_jobs([0], 21, 1, 200, 20, stride=5, rows=1000)
    assert [job.hist_back for job in down] == [21, 16, 11, 6, 1]

    up = packages.build_jobs([0], 1, 21, 200, 20, stride=5, rows=1000)
    assert [job.hist_back for job in up] == [1, 6, 11, 16, 21]

    clipped = packages.build_jobs([0], 1, 900, 200, 20, stride=1, rows=1000)
    assert clipped[0].hist_back == 1
    assert clipped[-1].hist_back == 799


def test_build_jobs_rejects_tiny_matrix() -> None:
    assert packages.build_jobs([0], 1, 3, 1, 20, rows=100) == []


def test_save_payloads_bulk_matches_plain(tmp_path, csv_4x20: np.ndarray) -> None:
    bulk = MarkerStore(tmp_path / "bulk.db")
    packages.collect_package(
        csv_4x20, "4x20.csv", [0], 3, 1, 200, bulk, workers=1, bulk=True
    )
    plain = MarkerStore(tmp_path / "plain.db")
    packages.collect_package(
        csv_4x20, "4x20.csv", [0], 3, 1, 200, plain, workers=1, bulk=False
    )

    assert bulk.count_matrices() == plain.count_matrices()
    assert bulk.count_markers() == plain.count_markers()
    assert _occurrence_rows(bulk) == _occurrence_rows(plain)
    bulk.close()
    plain.close()


def test_save_payloads_empty_returns_zero(tmp_path) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    saved = store.save_payloads([], archive="4x20.csv", order_index=0)
    assert saved == 0
    assert store.count_matrices() == 0
    store.close()
