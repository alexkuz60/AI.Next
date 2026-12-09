from __future__ import annotations

import numpy as np
import pandas as pd

import clusters


def _series(hits: list[int], family: str = "S|M|M|S|S|S|p1") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build occurrences where one family hits the winner on the given matrices."""
    rows = []
    total = len(hits)
    for index, hit in enumerate(hits):
        matrix_id = index + 1
        hist_back = total - index
        winner_track = 0
        other_track = 1
        rows.append(
            {
                "matrix_id": matrix_id,
                "marker_id": 1,
                "track": winner_track if hit else other_track,
                "order_index": 0,
                "hist_back": hist_back,
                "is_winner": 1 if hit else 0,
                "deep_parity": 1,
            }
        )
    occurrences = pd.DataFrame(rows)
    families = pd.DataFrame({"marker_id": [1], "family_key": [family]})
    return occurrences, families


def test_detects_planted_cluster() -> None:
    hits = [0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
    occurrences, families = _series(hits)
    result = clusters.detect_clusters(occurrences, families)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["duration"] == 5
    assert row["onset_hist_back"] == 8
    assert row["end_hist_back"] == 4
    assert row["decay"] == "return"
    assert row["amplitude_pp"] > 5.0


def test_short_run_is_not_a_cluster() -> None:
    hits = [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    occurrences, families = _series(hits)
    result = clusters.detect_clusters(occurrences, families)
    assert result.empty


def test_shuffled_winners_have_no_cluster() -> None:
    rng = np.random.default_rng(7)
    hits = [int(value) for value in (rng.random(40) < 0.05)]
    occurrences, families = _series(hits)
    result = clusters.detect_clusters(occurrences, families)
    assert result.empty


def test_family_key_includes_parity() -> None:
    assert clusters.family_key(("S", "M", "M", "S", "S", "S"), 1) == "S|M|M|S|S|S|p1"
    assert clusters.family_key(("S", "M", "M", "S", "S", "S"), 0) == "S|M|M|S|S|S|p0"


def test_family_summary_aggregates() -> None:
    hits = [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0]
    occurrences, families = _series(hits)
    result = clusters.detect_clusters(occurrences, families)
    summary = clusters.family_summary(result)
    assert len(summary) == 1
    assert summary.iloc[0]["clusters"] == 2
