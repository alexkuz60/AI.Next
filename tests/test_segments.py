from __future__ import annotations

import pandas as pd

import segments


def _occurrences(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    """One marker per matrix; the classes map drives the signature."""
    return pd.DataFrame(
        [
            {
                "matrix_id": matrix_id,
                "order_index": 0,
                "hist_back": hist_back,
                "marker_id": marker_id,
            }
            for matrix_id, hist_back, marker_id in rows
        ]
    )


def _classes(mapping: dict[int, tuple[str, ...]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"marker_id": key, "classes": value} for key, value in mapping.items()]
    )


def test_signature_counts_classes() -> None:
    frame = _occurrences([(1, 10, 1), (1, 10, 2), (1, 10, 3)])
    classes = _classes(
        {
            1: ("Z", "Z", "Z", "Z", "Z", "Z"),
            2: ("S", "S", "S", "S", "S", "S"),
            3: ("S", "S", "S", "S", "S", "S"),
        }
    )
    signature = segments.matrix_signature(frame, classes)
    assert len(signature) == 1
    assert signature.iloc[0]["signature"] == "S"


def test_segments_split_on_signature_change() -> None:
    frame = _occurrences([(1, 10, 1), (2, 9, 1), (3, 8, 2), (4, 7, 2)])
    classes = _classes(
        {
            1: ("Z", "Z", "Z", "Z", "Z", "Z"),
            2: ("S", "S", "S", "S", "S", "S"),
        }
    )
    found = segments.detect_segments(frame, classes)
    assert len(found) == 2
    assert found.iloc[0]["matrices"] == 2
    assert found.iloc[0]["start_hist_back"] == 10
    assert found.iloc[0]["end_hist_back"] == 9
    assert found.iloc[1]["matrices"] == 2


def test_boundaries_ignore_winners() -> None:
    frame = _occurrences([(1, 10, 1), (2, 9, 1), (3, 8, 2)])
    classes = _classes(
        {
            1: ("Z", "Z", "Z", "Z", "Z", "Z"),
            2: ("S", "S", "S", "S", "S", "S"),
        }
    )
    frame["is_winner"] = [1, 0, 1]
    first = segments.detect_segments(frame, classes)
    frame["is_winner"] = [0, 1, 0]
    second = segments.detect_segments(frame, classes)
    assert first[["start_hist_back", "end_hist_back"]].equals(
        second[["start_hist_back", "end_hist_back"]]
    )


def test_segment_of_matrix() -> None:
    frame = _occurrences([(1, 10, 1), (2, 9, 1), (3, 8, 2)])
    classes = _classes(
        {
            1: ("Z", "Z", "Z", "Z", "Z", "Z"),
            2: ("S", "S", "S", "S", "S", "S"),
        }
    )
    found = segments.detect_segments(frame, classes)
    assert segments.segment_of(found, 0, 10) == 0
    assert segments.segment_of(found, 0, 8) == 1
    assert segments.segment_of(found, 0, 100) is None
