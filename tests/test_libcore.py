from __future__ import annotations

import numpy as np
import pytest

import libcore as lc


def test_match_diff_deep() -> None:
    assert lc.matchDiffDeep(0, 0) == 0
    assert lc.matchDiffDeep(3, 0) == 3
    assert lc.matchDiffDeep(3, 1) == 2
    assert lc.matchDiffDeep(0, 1) == 0
    assert lc.matchDiffDeep(3, 2) == 3


def test_chances_to_percentes_sums_to_100() -> None:
    result = lc.chancesToPercentes([1, 1, 1])
    assert result.sum() == pytest.approx(100.0, abs=0.05)
    assert np.all(result >= 0)


def test_chances_to_percentes_all_zero() -> None:
    result = lc.chancesToPercentes([0, 0, 0])
    assert np.all(result == 0)


def test_create_shapes_and_annotations() -> None:
    shapes, annotations = lc.createShapesAndAnnotations(np.array([2, 5]), -1.0, 3.0)
    assert len(shapes) == 4
    assert len(annotations) == 2
    assert annotations[0]["text"] == "#1:x2"


def test_format_markers_map_to_table() -> None:
    markers = {"M0": [{"track": 0, "count": 1, "pos": [1]}]}
    table = lc.format_markers_map_to_table(markers, max_track=3)
    assert table.shape == (4, 1)
    assert table.at[0, "M0"] == [1]
    assert table.at[3, "M0"] == ""


def test_make_markers_map_with_indices_uses_depths() -> None:
    mr_map = [
        [lc.MarkerHit(deep=1, name="M0"), lc.MarkerHit(deep=5, name="M1")],
        [lc.MarkerHit(deep=10, name="M0"), lc.MarkerHit(deep=14, name="M0")],
    ]
    table = lc.make_markers_map_with_indices(mr_map, max_track=1)
    assert table.at[0, "M0"] == [1]
    assert table.at[0, "M1"] == [5]
    assert table.at[1, "M0"] == [10, 14]
    assert table.at[1, "M1"] == ""


def test_make_markers_map_with_indices_plain_names_fall_back_to_position() -> None:
    table = lc.make_markers_map_with_indices([["M0", "M1"]], max_track=0)
    assert table.at[0, "M0"] == [0]
    assert table.at[0, "M1"] == [1]


def test_calc_waves_min_max_uses_diff_deep() -> None:
    diff_waves = np.array([[1, 10], [2, 20]])
    matrix_waves = np.array([[3, 30], [4, 40]])
    y_min, y_max = lc.calcWavesMinMax(diff_waves, matrix_waves, 1, 1)
    assert (y_min, y_max) == (1.0, 40.0)
