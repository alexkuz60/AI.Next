from __future__ import annotations

import base64

import numpy as np
import pytest

import libdatas as ld
import trajectory as tj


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


def test_calc_all_tracks_group_window_adds_every_number() -> None:
    window = np.array([[1, 2], [2, 3], [1, 3]])
    mark, cumulative = ld.calcAllTracks(window, 3, 3)
    assert mark.tolist() == [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    assert cumulative[-1].tolist() == [2, 2, 2]
    assert int(cumulative[-1].sum()) == 6


def test_calc_all_tracks_group_rejects_short_window() -> None:
    with pytest.raises(ValueError, match="Длина окна"):
        ld.calcAllTracks(np.array([[1, 2], [3, 4]]), 3, 20)


def test_set_track_list_marks_several_winners() -> None:
    data = ld.setTrackList(0, 4, 0, None, win_tracks=[1, 3])
    assert data[0]["label"] == f"{ld.WIN_TRACK_ICON} Track 1"
    assert data[2]["label"] == f"{ld.WIN_TRACK_ICON} Track 3"
    assert data[1]["label"] == "Track 2"


def test_active_tracks_mask_ignores_out_of_range() -> None:
    assert ld.active_tracks(4, [2, 9]).tolist() == [True, False, True, True]
    assert ld.active_tracks(3).tolist() == [True, True, True]


def test_set_track_list_disables_off_tracks() -> None:
    data = ld.setTrackList(0, 4, 0, 2, off_tracks=[2, 9])
    assert [item["disabled"] for item in data] == [False, True, False, False]
    assert data[1]["label"] == f"{ld.WIN_TRACK_ICON} Track 2"
    assert ld.setTrackList(0, 3, 0)[0]["disabled"] is False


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


def test_calc_inverse_matrix_shape() -> None:
    order_data = np.array([1, 2, 1, 3])
    matrix_f = ld.calcInverseMatrix(order_data[::-1], 4, 3, 3)
    assert matrix_f.shape == (3, 4)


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


def test_content_checksum_matches_archive(tmp_path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("1\t2\t3\t4\n5\t6\t7\t8\n", encoding="utf-8")
    content = "data:text/csv;base64," + base64.b64encode(path.read_bytes()).decode()

    assert ld.contentChecksum(content) == tj.load_archive(path).checksum


def test_prepare_wave_fft_zero_levels_stay_zero() -> None:
    levels = np.array([[1, 1], [0, 0], [-1, -1], [0, 0]])
    data = ld.prepare_wave_fft_data(levels)

    for column in range(levels.shape[1]):
        fft_y = data[column]["fft_y"]
        zero_rows = np.flatnonzero(levels[:, column] == 0)
        assert np.all(fft_y[0, zero_rows] == 0)


