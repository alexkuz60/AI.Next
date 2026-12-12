from __future__ import annotations

import base64

import numpy as np
import pytest

import libdatas as ld


def test_calc_all_tracks_shapes_and_values() -> None:
    order_data = np.array([1, 2, 1, 3])
    mark, cumulative = ld.calcAllTracks(order_data, 4, 3)
    assert mark.shape == (4, 3)
    assert cumulative.shape == (4, 3)
    assert mark[0].tolist() == [1, 0, 0]
    assert cumulative[-1].tolist() == [2, 1, 1]


def test_calc_all_tracks_off_tracks_zero_columns() -> None:
    order_data = np.array([1, 2, 1, 3])
    mark, cumulative = ld.calcAllTracks(order_data, 4, 3, off_tracks=[2])
    assert mark[:, 1].tolist() == [0, 0, 0, 0]
    assert cumulative[-1].tolist() == [2, 0, 1]


def test_active_tracks_mask_ignores_out_of_range() -> None:
    assert ld.active_tracks(4, [2, 9]).tolist() == [True, False, True, True]
    assert ld.active_tracks(3).tolist() == [True, True, True]


def test_set_track_list_disables_off_tracks() -> None:
    data = ld.setTrackList(0, 4, 0, 2, off_tracks=[2, 9])
    assert [item["disabled"] for item in data] == [False, True, False, False]
    assert data[1]["label"] == f"{ld.WIN_TRACK_ICON} Track 2"
    assert ld.setTrackList(0, 3, 0)[0]["disabled"] is False


def test_local_maxima_skips_off_tracks() -> None:
    sum_tracks = np.array([[0, 0, 1, 2], [0, 0, 1, 2]])
    assert ld.local_maxima(sum_tracks, 0, 11) == [(1, 0), (0, 0)]
    assert ld.local_maxima(sum_tracks, 0, 11, off_tracks=[1]) == []


def test_homo_prognosis_skips_off_tracks() -> None:
    sum_tracks = np.array([[0, 0, 1], [0, 0, 2]])
    assert ld.homoPrognosis(sum_tracks, [[0, 0]]) == [0.5, 0.5, 0.0]
    assert ld.homoPrognosis(sum_tracks, [[0, 0]], off_tracks=[2, 3]) == [1.0, 0.0, 0.0]


def test_calc_all_tracks_rejects_short_window() -> None:
    with pytest.raises(ValueError, match="Длина окна"):
        ld.calcAllTracks(np.array([1, 2, 3]), 5, 20)


def test_calc_all_tracks_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="диапазоне"):
        ld.calcAllTracks(np.array([1, 2, 17, 4, 5]), 5, 10)


def test_calc_passport_histogram() -> None:
    matrix = np.array([[0, 1], [0, 1], [1, 0]])
    passport = ld.calcPassport(matrix, max_deep=2)
    assert passport.tolist() == [[1, 1], [1, 1], [1, 1]]


def test_extract_track_xy_absent_track() -> None:
    separate = np.zeros((5, 3), dtype=np.int32)
    separate[0, 0] = 1
    cumulative = np.cumsum(separate, axis=0, dtype=np.int32)
    track, leap = ld.extract_track_xy(separate, cumulative, 2)
    assert track.shape[0] == 2
    assert leap.shape == (2, 2)


def test_calc_leap_points_shapes() -> None:
    passport = np.array([[1, 0], [0, 1], [1, 0]])
    leap_points = [np.array([[0, 1, 2], [0, 1, 1]])]
    heatmap, zones = ld.calcLeapPoints(passport, leap_points)
    assert heatmap.shape == (2, 3)
    assert len(zones) == 1
    assert zones[0].tolist() == [1]


def test_calc_waves_for_deep_levels() -> None:
    passport = np.array([[2, 1, 0], [0, 1, 2]])
    levels, diff = ld.calcWavesForDeepLevels(passport, 3)
    assert levels.shape == passport.shape
    assert diff.shape == passport.shape
    assert (levels + diff == passport).all()


def test_prepare_wave_fft_data_shapes() -> None:
    levels = np.array([[1, -1], [2, 0], [3, 1]])
    result = ld.prepare_wave_fft_data(levels)
    assert set(result) == {0, 1}
    assert result[0]["fft_y"].shape == (2, 3)


def test_parse_numeric_csv_comma() -> None:
    arr = ld._parse_numeric_csv("1,2\n3,4\n")
    assert arr.tolist() == [[1, 2], [3, 4]]


def test_parse_numeric_csv_single_column() -> None:
    arr = ld._parse_numeric_csv("1\n2\n3\n")
    assert arr.shape == (3, 1)


def test_parse_numeric_csv_rejects_text() -> None:
    with pytest.raises(ValueError, match="числовая матрица"):
        ld._parse_numeric_csv("date,value\n1,2\n")


def test_read_file_content_base64() -> None:
    content = "data:text/csv;base64," + base64.b64encode(b"1\t2\n3\t4\n").decode()
    arr, rows, cols = ld.readFileContent(content, False)
    assert arr.tolist() == [[1, 2], [3, 4]]
    assert (rows, cols) == (2, 2)


def test_read_file_content_rejects_empty() -> None:
    with pytest.raises(ValueError, match="Пустой файл"):
        ld.readFileContent("", False)


def test_match_prognosis_nonzero(csv_4x20: np.ndarray) -> None:
    import pipeline

    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    assert sum(core.chances) > 0
    assert core.mr_table.shape[0] == 20


def test_mr_table_cells_hold_depths(csv_4x20: np.ndarray) -> None:
    import pipeline

    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    assert core.marker_occurrences
    for occurrence in core.marker_occurrences:
        cell = core.mr_table.at[occurrence.track, occurrence.marker_name]
        assert cell != ""
        assert occurrence.deep in cell


def test_calc_inverse_matrix_shape() -> None:
    order_data = np.array([1, 2, 1, 3])
    matrix_f = ld.calcInverseMatrix(order_data[::-1], 4, 3, 3)
    assert matrix_f.shape == (3, 4)


def test_homo_prognosis_shares_cells() -> None:
    sum_tracks = np.zeros((3, 6), dtype=int)
    sum_tracks[0] = [1, 1, 1, 1, 1, 1]
    sum_tracks[1] = [2, 2, 0, 0, 0, 2]
    sum_tracks[2] = [0, 0, 0, 0, 0, 3]

    chances = ld.homoPrognosis(sum_tracks, [[0, 1], [1, 2], [2, 3]])

    assert chances == pytest.approx([0.2, 0.2, 0.1, 0.1, 0.1, 0.3])


def test_homo_prognosis_without_cells() -> None:
    sum_tracks = np.zeros((2, 4), dtype=int)
    assert ld.homoPrognosis(sum_tracks, []) == [0.0, 0.0, 0.0, 0.0]
    assert ld.homoPrognosis(sum_tracks, [[9, 9]]) == [0.0, 0.0, 0.0, 0.0]


def test_chances_methods_data_disables_homo() -> None:
    assert [
        item.get("disabled", False) for item in ld.chancesMethodsData(False)
    ] == [False, True]
    assert [
        item.get("disabled", False) for item in ld.chancesMethodsData(True)
    ] == [False, False]


def test_extract_track_xy_stays_inside_matrix() -> None:
    separate = np.zeros((6, 3), dtype=int)
    separate[0, 0] = 1
    separate[3, 0] = 1
    cumulative = np.cumsum(separate, axis=0)

    xy, _ = ld.extract_track_xy(separate, cumulative, 1)

    assert int(xy[0].min()) >= 0
    assert int(xy[0].max()) <= separate.shape[0] - 1


def test_apply_sort_is_the_single_sorting_point() -> None:
    data = np.array([[2, 1], [4, 3]])

    assert ld.apply_sort(data, False) is data
    assert ld.apply_sort(data, True).tolist() == [[1, 2], [3, 4]]
    assert data.tolist() == [[2, 1], [4, 3]]


def test_read_file_content_keeps_raw_order() -> None:
    content = "data:text/csv;base64," + base64.b64encode(b"2\t1\n4\t3\n").decode()
    arr, rows, cols = ld.readFileContent(content, True)

    assert arr.tolist() == [[2, 1], [4, 3]]
    assert (rows, cols) == (2, 2)


def test_prepare_wave_fft_zero_levels_stay_zero() -> None:
    levels = np.array([[1, 1], [0, 0], [-1, -1], [0, 0]])
    data = ld.prepare_wave_fft_data(levels)

    for column in range(levels.shape[1]):
        fft_y = data[column]["fft_y"]
        zero_rows = np.flatnonzero(levels[:, column] == 0)
        assert np.all(fft_y[0, zero_rows] == 0)


def test_pair_windows_shift_by_one_depth() -> None:
    levels = np.array([[1, 10, 100], [2, 20, 200], [3, 30, 300], [4, 40, 400]])
    waves = levels * 10

    first, second = ld.pair_windows(levels, waves, 2, 0)

    assert (first.deep, first.pair_role) == (0, 0)
    assert first.level == (2, 3, 4)
    assert (second.deep, second.pair_role) == (1, 1)
    assert second.level == (30, 40, 40)


def test_pair_windows_clamp_edges() -> None:
    levels = np.array(
        [[0, 10, 100], [1, 11, 101], [2, 12, 102], [3, 13, 103]]
    )

    first, second = ld.pair_windows(levels, levels, 0, 1)

    assert first.level == (10, 10, 11)
    assert second.level == (100, 101, 102)


def test_pair_windows_drop_partner_on_last_depth() -> None:
    levels = np.arange(12).reshape(4, 3)

    windows = ld.pair_windows(levels, levels, 1, 2)

    assert len(windows) == 1
    assert windows[0].deep == 2


def test_step_lengths_forward_and_last_repeat() -> None:
    assert ld.step_lengths(np.array([2, 5, 9])) == [3, 4, 4]
    assert ld.step_lengths(np.array([7])) == [0]
    assert ld.step_lengths(np.array([])) == []


def test_local_maxima_pick_last_bumps() -> None:
    sum_tracks = np.array(
        [
            [0, 0, 0, 0],
            [1, 1, 1, 2],
            [1, 1, 1, 3],
        ]
    )
    assert ld.local_maxima(sum_tracks, parity=None, count=11) == [
        (2, 1),
        (1, 1),
        (0, 0),
    ]
    assert ld.local_maxima(sum_tracks, parity=None, count=2) == [
        (2, 1),
        (1, 1),
    ]
    assert ld.local_maxima(sum_tracks, parity=0, count=11) == [(0, 0)]
    assert ld.local_maxima(sum_tracks, parity=1, count=11) == [
        (2, 1),
        (1, 1),
    ]


def test_local_maxima_filters_depth_parity_not_track_parity() -> None:
    sum_tracks = np.array(
        [
            [0, 0, 1, 1],
            [0, 1, 1, 2],
        ]
    )
    assert ld.local_maxima(sum_tracks, parity=0, count=11) == []
    assert ld.local_maxima(sum_tracks, parity=1, count=11) == [(1, 1)]


def test_homo_chances_sum_to_one() -> None:
    sum_tracks = np.array(
        [
            [0, 0, 0, 0],
            [1, 1, 1, 2],
            [1, 1, 1, 3],
        ]
    )
    chances = ld.homo_chances(sum_tracks, parity=None, count=2)
    assert len(chances) == 4
    assert abs(sum(chances) - 1.0) < 1e-12
    assert chances[3] == 0.0

    even = ld.homo_chances(sum_tracks, parity=0, count=2)
    assert even == [0.25, 0.25, 0.25, 0.25]


def test_match_prognosis_marks_every_zone() -> None:
    levels = np.array(
        [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]]
    )
    zones = [np.array([1, 2])]

    result = ld.matchPrognosis(levels, levels, zones, 2)

    assert result.zones_total == 2
    assert result.zones_marked == 2
    assert result.pairs_skipped == 0
    assert len(result.occurrences) == 4
    assert {occ.pair_role for occ in result.occurrences} == {0, 1}
