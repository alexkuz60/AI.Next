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


def test_positive_top_tracks_does_not_fill_with_zeros() -> None:
    top, size = lc.positive_top_tracks([0.0, 0.4, 0.0, 0.6, 0.0], 5)
    assert top == {2, 4}
    assert size == 2
    top, size = lc.positive_top_tracks([0.4, 0.4, 0.2], 2)
    assert top == {1, 2}
    assert size == 3
    assert lc.positive_top_tracks([0.0, 0.0], 5) == (set(), 0)


def test_create_shapes_and_annotations() -> None:
    shapes, annotations = lc.createShapesAndAnnotations(np.array([2, 5]), -1.0, 3.0)
    assert len(shapes) == 4
    assert len(annotations) == 2
    assert annotations[0]["text"] == "#1:x2"


def test_create_shapes_and_annotations_uses_marker_labels() -> None:
    _, annotations = lc.createShapesAndAnnotations(
        np.array([2, 5]), -1.0, 3.0, ["M3", "M7"]
    )
    assert [item["text"] for item in annotations] == ["#1:M3", "#2:M7"]


def test_create_shapes_and_annotations_missing_label_is_a_dash() -> None:
    _, annotations = lc.createShapesAndAnnotations(
        np.array([2, 5]), -1.0, 3.0, ["M3"]
    )
    assert [item["text"] for item in annotations] == ["#1:M3", "#2:—"]


def test_zone_marker_labels_show_all_track_markers() -> None:
    matrix = ((0, 0, 0), (0, 0, 0))
    occurrences = [
        lc.MarkerOccurrence(0, 0, 1, None, "M3", matrix),
        lc.MarkerOccurrence(0, 2, 3, None, "M7", matrix),
        lc.MarkerOccurrence(0, 4, 5, None, "M9", matrix),
        lc.MarkerOccurrence(1, 1, 2, None, "M11", matrix),
    ]
    assert lc.zone_marker_labels(occurrences, 0, 5) == ["M3", "—", "M7", "—", "M9"]


def test_zone_marker_labels_join_names_in_depth_order() -> None:
    matrix = ((0, 0, 0), (0, 0, 0))
    occurrences = [
        lc.MarkerOccurrence(0, 0, 4, None, "M5", matrix),
        lc.MarkerOccurrence(0, 0, 2, None, "M2", matrix),
        lc.MarkerOccurrence(0, 0, 6, None, "M2", matrix),
    ]
    assert lc.zone_marker_labels(occurrences, 0, 1) == ["M2,M5"]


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


def test_amplitude_class_buckets() -> None:
    assert lc.amplitude_class(0) == "Z"
    assert lc.amplitude_class(1) == "N"
    assert lc.amplitude_class(-1) == "N"
    assert lc.amplitude_class(2) == "S"
    assert lc.amplitude_class(-2) == "S"
    assert lc.amplitude_class(3) == "M"
    assert lc.amplitude_class(-5) == "M"
    assert lc.amplitude_class(6) == "L"
    assert lc.amplitude_class(12) == "L"


def test_amplitude_order_keeps_sign() -> None:
    assert lc.amplitude_order(0) == 0
    assert lc.amplitude_order(1) == 1
    assert lc.amplitude_order(-1) == -1
    assert lc.amplitude_order(2) == 2
    assert lc.amplitude_order(-8) == -4
    assert lc.amplitude_order(12) == 4


def test_wave_slope_and_zero_crossing() -> None:
    assert lc.wave_slope(1, 3) == 1
    assert lc.wave_slope(3, 1) == -1
    assert lc.wave_slope(2, 2) == 0
    assert lc.zero_crossing(2, -1)
    assert lc.zero_crossing(-3, 1)
    assert not lc.zero_crossing(0, 1)
    assert not lc.zero_crossing(1, 2)


def test_marker_key_collapses_large_amplitudes() -> None:
    big = lc.marker_key([8, 12, 9], [-8, -12, -9], 3)
    small = lc.marker_key([6, 7, 6], [-6, -7, -6], 3)
    assert big == small
    assert big.classes() == ("L", "L", "L", "L", "L", "L")


def test_marker_key_keeps_near_zero_distinct() -> None:
    zero = lc.marker_key([0, 0, 0], [0, 0, 0], 2)
    one = lc.marker_key([1, 1, 1], [1, 1, 1], 2)
    two = lc.marker_key([2, 2, 2], [2, 2, 2], 2)
    assert len({zero, one, two}) == 3


def test_marker_key_parity_is_part_of_the_key() -> None:
    even = lc.marker_key([1, 2, 3], [1, 2, 3], 2)
    odd = lc.marker_key([1, 2, 3], [1, 2, 3], 3)
    assert even != odd
    assert even.signature != odd.signature


def test_marker_key_from_matrix_matches_key() -> None:
    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    assert lc.marker_key_from_matrix(matrix, 1) == lc.marker_key(
        [1, 2, 3], [4, 5, 6], 1
    )


def test_track_charge_divides_by_accumulation_speed() -> None:
    charge = lc.track_charge([0.5, 0.5], track_len=10, matrix_size=240)
    assert charge == [12.0, 12.0]
    assert lc.track_charge([0.5], track_len=0, matrix_size=240) == [0.0]
    assert lc.track_charge([0.5], track_len=10, matrix_size=0) == [0.0]


def test_zone_marker_labels_ignore_pair_partner() -> None:
    matrix = ((1, 2, 3), (4, 5, 6))
    occurrences = [
        lc.MarkerOccurrence(0, 0, 1, None, "M3", matrix, pair_role=0),
        lc.MarkerOccurrence(0, 0, 2, None, "M7", matrix, pair_role=1),
    ]
    assert lc.zone_marker_labels(occurrences, 0, 1) == ["M3"]


def test_complex_fft_recovers_sine_frequency() -> None:
    x = np.arange(64)
    sine = np.sin(2 * np.pi * 4 * x / 64)
    levels = np.column_stack([sine, sine])
    result = lc.complex_fft(levels, detrend="none")
    peak = int(np.argmax(result["amplitude"][:32, 0]))
    assert peak == 4


def test_complex_fft_detrend_removes_zero_harmonic() -> None:
    x = np.arange(64)
    levels = np.column_stack([3.0 * x + 10.0, 3.0 * x + 10.0])
    result = lc.complex_fft(levels, detrend="linear")
    assert result["amplitude"][0, 0] < 1e-9
    assert result["amplitude"][0, 1] < 1e-9


def test_complex_fft_rejects_unknown_detrend() -> None:
    with pytest.raises(ValueError):
        lc.complex_fft(np.zeros((4, 2)), detrend="cubic")
