from __future__ import annotations

import numpy as np
import pytest

import libcore as lc
import pipeline


def test_calc_all_datas_smoke(csv_4x20: np.ndarray) -> None:
    fig_matrix, fig_chances, levels_store, mr_table, calc_time = pipeline.calcAllDatas(
        csv_4x20[1:201, 0], 200, 20, 0, 0
    )
    assert len(fig_matrix.data) == 7
    assert len(fig_chances.data) == 1
    assert set(levels_store) == {"diff_waves", "matrix_levels", "levels_fft", "leaps_zones"}
    assert mr_table.shape[0] == 20
    assert calc_time >= 0


def test_calc_f_does_not_crash(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0, calc_f=True)
    assert core.matrix_f.shape == (20, 200)
    fig = pipeline.build_matrix_figure(core, [0.5, 0.5], 1)
    assert len(fig.data) == 8


def test_deep_mode_changes_figure(csv_4x20: np.ndarray) -> None:
    core0 = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    core1 = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 1)
    fig0 = pipeline.build_matrix_figure(core0, [0.5, 0.5], 1)
    fig1 = pipeline.build_matrix_figure(core1, [0.5, 0.5], 1)
    assert fig0.to_json() != fig1.to_json()


def test_track_zones_follow_track(csv_4x20: np.ndarray) -> None:
    core0 = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    core5 = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 5, 0)
    assert len(core0.leaps_zones[0]) != len(core5.leaps_zones[5])
    fig0 = pipeline.build_matrix_figure(core0, [0.5, 0.5], 1)
    fig5 = pipeline.build_matrix_figure(core5, [0.5, 0.5], 1)
    assert fig0.to_json() != fig5.to_json()


def test_deep_is_clamped(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    fig = pipeline.build_matrix_figure(core, [0.5, 0.5], 999)
    assert len(fig.data) == 7


def test_track_max_deep_matches_sum_tracks(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    assert np.array_equal(core.track_max_deep, core.sum_tracks[-1, :])


def test_chances_figure_follows_winner(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    fig0 = pipeline.build_chances_figure(core, 3, [7])
    fig1 = pipeline.build_chances_figure(core, 9, [7])
    assert fig0.to_json() != fig1.to_json()
    assert [shape.y0 for shape in fig0.layout.shapes] == [6.5, 2.5]
    assert [shape.y0 for shape in fig1.layout.shapes] == [6.5, 8.5]


def test_compute_core_off_tracks_thins_matrix(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    thinned = pipeline.compute_core(
        csv_4x20[1:201, 0], 200, 20, 0, 0, off_tracks=[3, 7]
    )
    assert thinned.sum_tracks[:, 2].tolist() == [0] * 200
    assert thinned.sum_tracks[:, 6].tolist() == [0] * 200
    assert thinned.chances[2] == 0.0
    assert thinned.chances[6] == 0.0
    assert thinned.passport_h.sum(axis=1).tolist() == [18] * 200
    assert core.passport_h.sum(axis=1).tolist() == [20] * 200
    assert np.array_equal(
        thinned.sum_tracks[:, [0, 1]], core.sum_tracks[:, [0, 1]]
    )


def test_chances_for_methods_sums(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    cells = [[0, 0], [10, 1]]

    test_only = pipeline.chances_for_methods(
        core.chances, core.sum_tracks, ["test-marker"], cells
    )
    homo_only = pipeline.chances_for_methods(
        core.chances, core.sum_tracks, ["homo"], cells
    )
    both = pipeline.chances_for_methods(
        core.chances, core.sum_tracks, ["test-marker", "homo"], cells
    )

    assert both == pytest.approx(np.asarray(test_only) + np.asarray(homo_only))
    assert sum(homo_only) == pytest.approx(1.0)


def test_compute_chances_matches_core(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    chances, sum_tracks = pipeline.compute_chances(csv_4x20[1:201, 0], 200, 20)

    assert chances == pytest.approx(core.chances)
    assert np.array_equal(sum_tracks, core.sum_tracks)


def test_chances_lines_match_archive_top_row(csv_4x20: np.ndarray) -> None:
    import callbacks as cb
    from state import CalcCache, FileEntry, FileStore

    store, cache = FileStore(), CalcCache()
    upload_id = store.put(
        FileEntry(filename="4x20.csv", data=csv_4x20, nums=20, orders=4)
    )
    props = {"upload_id": upload_id, "nums": 20, "orders": 4, "deep_mode": 0}
    top_row = [int(v) for v in csv_4x20[0]]
    for order in range(4):
        recalc = cb.handle_recalc(
            "id-order-select", 1, str(order + 1), 1, 200, 0.5, "1",
            False, False, 0, props, store, cache,
        )
        shapes = recalc[1].layout.shapes
        assert shapes[-1].fillcolor == "rgba(255,255,255,0.22)"
        assert shapes[-1].y0 == top_row[order] - 0.5
        others = [top_row[o] for o in range(4) if o != order]
        assert [shape.y0 for shape in shapes[:-1]] == [value - 0.5 for value in others]


def test_compute_prognosis_series_gap_and_class() -> None:
    data = np.array(
        [
            [1, 2],
            [1, 2],
            [3, 4],
            [1, 2],
            [5, 6],
            [7, 8],
            [9, 10],
        ],
        dtype=int,
    )
    series = pipeline.compute_prognosis_series(data, 3)
    assert len(series) == 6
    assert list(series.columns) == list(pipeline.PROGNOSIS_COLUMNS)

    first = series.iloc[0]
    assert (first["hist_back"], first["order"], first["track"]) == (1, 1, 1)
    assert first["gap"] == 0
    assert first["track_len"] == 2
    assert first["freq_class"] == "repeated"
    assert bool(first["repeated"]) is True
    assert first["display_class"] == "repeated"

    second = series.iloc[1]
    assert (second["hist_back"], second["order"], second["track"]) == (2, 1, 1)
    assert second["gap"] == 1
    assert second["track_len"] == 1
    assert second["freq_class"] == "very_frequent"
    assert bool(second["repeated"]) is False

    third = series.iloc[2]
    assert (third["hist_back"], third["order"], third["track"]) == (3, 1, 3)
    assert third["gap"] == 3
    assert third["track_len"] == 0
    assert third["freq_class"] == "very_frequent"
    assert third["display_class"] == "very_frequent"


def test_prognosis_gap_uses_most_recent_appearance() -> None:
    # Winner 1 (row 0) appears in the window at rows 2 and 4: the gap is the
    # distance to the most recent one (row 2), not to the oldest (row 4).
    data = np.array([[1], [9], [1], [9], [1], [9], [9]], dtype=int)
    series = pipeline.compute_prognosis_series(data, 4)
    first = series.iloc[0]
    assert first["gap"] == 1
    assert first["track_len"] == 2
    assert first["display_class"] == "very_frequent"


def test_prognosis_class_matches_gap_on_archive(csv_4x20: np.ndarray) -> None:
    series = pipeline.compute_prognosis_series(csv_4x20, 5)
    for gap, name in zip(series["gap"], series["display_class"], strict=True):
        assert name == lc.gap_freq_class(int(gap))


def test_compute_prognosis_series_sorted_flag() -> None:
    data = np.array([[3, 1], [2, 4], [5, 6], [7, 8], [9, 10]], dtype=int)
    plain = pipeline.compute_prognosis_series(data, 2, sorted_flag=False)
    ordered = pipeline.compute_prognosis_series(data, 2, sorted_flag=True)
    assert list(plain["track"]) != list(ordered["track"])
    assert list(ordered["track"]) == [1, 2, 3, 4]


def test_prognosis_series_stops_before_winner_row() -> None:
    data = np.arange(1, 13, dtype=int).reshape(6, 2)
    series = pipeline.compute_prognosis_series(data, 3)
    assert int(series["hist_back"].max()) == 6 - 3 - 1
    assert int(series["hist_back"].min()) == 1


def test_chances_for_methods_normalizes_each_method(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    cells = [[0, 0], [10, 1]]

    test_only = pipeline.chances_for_methods(
        core.chances, core.sum_tracks, ["test-marker"], cells
    )
    both = pipeline.chances_for_methods(
        core.chances, core.sum_tracks, ["test-marker", "homo"], cells
    )

    assert sum(test_only) == pytest.approx(1.0)
    assert sum(both) == pytest.approx(2.0)


def test_compute_core_without_fft_keeps_markers(csv_4x20: np.ndarray) -> None:
    full = pipeline.compute_core(csv_4x20[1:201, 0], 200, 20, 0, 0)
    light = pipeline.compute_core(
        csv_4x20[1:201, 0], 200, 20, 0, 0, with_fft=False
    )

    assert light.levels_fft == {}
    assert light.chances == pytest.approx(full.chances)
    assert light.marker_occurrences == full.marker_occurrences
