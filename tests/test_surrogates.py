from __future__ import annotations

import numpy as np
import pandas as pd

import clusters as cl
import surrogates


def test_block_permute_keeps_blocks_and_multiset() -> None:
    values = np.arange(10)
    rng = np.random.default_rng(1)
    permuted = surrogates.block_permute(values, block=3, rng=rng)
    assert sorted(permuted.tolist()) == list(range(10))
    blocks = [set(permuted[start : start + 3].tolist()) for start in range(0, 9, 3)]
    assert blocks == [{0, 1, 2}, {3, 4, 5}, {6, 7, 8}]


def test_block_permute_empty() -> None:
    rng = np.random.default_rng(1)
    assert surrogates.block_permute(np.array([]), block=3, rng=rng).size == 0


def test_stationary_bootstrap_preserves_size_and_values() -> None:
    values = np.arange(12)
    rng = np.random.default_rng(2)
    sample = surrogates.stationary_bootstrap(values, avg_block=4, rng=rng)
    assert sample.shape == values.shape
    assert set(sample.tolist()) <= set(values.tolist())


def test_null_picture_returns_runs() -> None:
    data = np.array([[1], [2], [3], [4], [1], [2], [3], [4], [1], [2]])
    matrices = pd.DataFrame(
        [
            {"matrix_id": 1, "order_index": 0, "hist_back": 6},
            {"matrix_id": 2, "order_index": 0, "hist_back": 2},
        ]
    )
    occurrences = pd.DataFrame(
        [
            {"matrix_id": 1, "marker_id": 1, "track": 0, "is_winner": 1, "order_index": 0, "hist_back": 6},
            {"matrix_id": 1, "marker_id": 1, "track": 1, "is_winner": 0, "order_index": 0, "hist_back": 6},
            {"matrix_id": 2, "marker_id": 1, "track": 0, "is_winner": 0, "order_index": 0, "hist_back": 2},
            {"matrix_id": 2, "marker_id": 1, "track": 1, "is_winner": 1, "order_index": 0, "hist_back": 2},
        ]
    )
    families = pd.DataFrame({"marker_id": [1], "family_key": ["Z|Z|Z|Z|Z|Z|p0"]})
    top_map = {1: {1}, 2: {2}}
    null = surrogates.null_picture(
        matrices,
        occurrences,
        families,
        data,
        top_map,
        params=cl.ClusterParams(base_window=2, excess_pp=5.0, min_duration=2),
        runs=3,
        block=2,
        seed=0,
    )
    assert len(null) == 3
    assert set(null.columns) == {"run", "clusters", "hit_rate"}
    assert null["hit_rate"].between(0, 100).all()


def test_null_picture_marks_winner_one_based(monkeypatch) -> None:
    data = np.arange(1, 11, dtype=int).reshape(-1, 1)
    matrices = pd.DataFrame(
        [
            {"matrix_id": 1, "order_index": 0, "hist_back": 5},
            {"matrix_id": 2, "order_index": 0, "hist_back": 2},
        ]
    )
    occurrences = pd.DataFrame(
        [
            {"matrix_id": 1, "marker_id": 1, "track": 4, "is_winner": 0},
            {"matrix_id": 1, "marker_id": 1, "track": 3, "is_winner": 0},
            {"matrix_id": 2, "marker_id": 1, "track": 1, "is_winner": 0},
            {"matrix_id": 2, "marker_id": 1, "track": 0, "is_winner": 0},
        ]
    )
    families = pd.DataFrame({"marker_id": [1], "family_key": ["Z|Z|Z|Z|Z|Z|p0"]})
    captured: list[tuple[int, int, int]] = []

    def fake_detect(frame, _families, _params=None):
        captured.extend(
            (int(matrix), int(track), int(flag))
            for matrix, track, flag in zip(
                frame["matrix_id"], frame["track"], frame["is_winner"], strict=True
            )
        )
        return pd.DataFrame()

    monkeypatch.setattr(surrogates.cl, "detect_clusters", fake_detect)
    surrogates.null_picture(
        matrices,
        occurrences,
        families,
        data,
        {1: {1}, 2: {2}},
        runs=1,
        block=100,
        seed=0,
    )
    flags = {(matrix, track): flag for matrix, track, flag in captured}
    assert flags[(1, 4)] == 1
    assert flags[(1, 3)] == 0
    assert flags[(2, 1)] == 1
    assert flags[(2, 0)] == 0


def test_envelope_summary() -> None:
    null = pd.DataFrame(
        [
            {"run": 0, "clusters": 1, "hit_rate": 50.0},
            {"run": 1, "clusters": 3, "hit_rate": 60.0},
            {"run": 2, "clusters": 2, "hit_rate": 55.0},
        ]
    )
    summary = surrogates.envelope(null)
    assert len(summary) == 2
    clusters_row = summary[summary["metric"] == "clusters"].iloc[0]
    assert clusters_row["mean"] == 2.0
    assert clusters_row["max"] == 3.0
