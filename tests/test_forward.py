from __future__ import annotations

import numpy as np
import pandas as pd

import forward


def test_matrix_metrics_hit_and_gap() -> None:
    chances = [0.05, 0.30, 0.10, 0.55]
    metrics = forward.matrix_metrics(chances, winner_track=4, top_k=2)
    assert metrics["hit_top_k"] == 1
    assert metrics["leader_track"] == 4
    assert metrics["leader_gap"] == 0.25
    assert metrics["comochek_size"] == 4
    assert metrics["tie_flag"] == 0


def test_matrix_metrics_zero_chance_winner_is_not_hit() -> None:
    chances = [0.05, 0.30, 0.10, 0.55, 0.0]
    metrics = forward.matrix_metrics(chances, winner_track=5, top_k=5)
    assert metrics["hit_top_k"] == 0
    assert metrics["comochek_size"] == 4


def test_matrix_metrics_miss() -> None:
    chances = [0.05, 0.30, 0.10, 0.55]
    metrics = forward.matrix_metrics(chances, winner_track=1, top_k=1)
    assert metrics["hit_top_k"] == 0
    assert metrics["leader_track"] == 4


def test_matrix_metrics_ties_are_deterministic() -> None:
    metrics = forward.matrix_metrics(
        [0.25, 0.25, 0.25, 0.25],
        winner_track=2,
        top_k=2,
    )
    assert metrics["hit_top_k"] == 1
    assert metrics["leader_track"] == 1
    assert metrics["leader_gap"] == 0.0
    assert metrics["tie_flag"] == 1


def test_matrix_metrics_group_coverage() -> None:
    chances = [0.05, 0.30, 0.10, 0.55]
    metrics = forward.matrix_metrics(
        chances, winner_track=None, top_k=2, winner_tracks=[2, 4, 1]
    )
    assert metrics["hit_top_k"] == 1
    assert metrics["hit_any"] == 1
    assert metrics["coverage"] == 2


def test_matrix_metrics_empty() -> None:
    metrics = forward.matrix_metrics([], winner_track=0)
    assert metrics == {
        "hit_top_k": 0,
        "hit_any": 0,
        "coverage": 0,
        "leader_track": -1,
        "leader_gap": 0.0,
        "comochek_size": 0,
        "tie_flag": 0,
    }


def test_forward_table_reads_winner_forward() -> None:
    rng = np.random.default_rng(3)
    data = rng.integers(1, 6, size=(60, 2))
    matrices = pd.DataFrame(
        [
            {"matrix_id": 1, "order_index": 0, "hist_back": 40, "win_track": 2},
            {"matrix_id": 2, "order_index": 0, "hist_back": 20, "win_track": 1},
        ]
    )
    table = forward.forward_table(matrices, data, matrix_size=20, max_nums=5)
    assert len(table) == 2
    assert set(table.columns) >= {"hit_top_k", "leader_gap", "leader_track"}
    assert table["hit_top_k"].isin([0, 1]).all()


def test_summarize_hit_rate() -> None:
    table = pd.DataFrame(
        [
            {"matrix_id": 1, "order_index": 0, "hit_top_k": 1, "leader_gap": 0.2},
            {"matrix_id": 2, "order_index": 0, "hit_top_k": 0, "leader_gap": 0.4},
            {"matrix_id": 3, "order_index": 1, "hit_top_k": 1, "leader_gap": 0.1},
        ]
    )
    summary = forward.summarize(table)
    assert summary.iloc[0]["order_num"] == 1
    assert summary.iloc[0]["hit_rate"] == 50.0
    assert summary.iloc[1]["hit_rate"] == 100.0
