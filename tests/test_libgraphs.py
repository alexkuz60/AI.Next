from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import libgraphs as lg


def test_draw_matrix_with_calc_f() -> None:
    data_h = np.ones((3, 4))
    data_f = np.ones((3, 4))
    track = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    leaps = np.ones((3, 4))
    fig = lg.drawMatrix(data_h, True, data_f, track, leaps)
    assert len(fig.data) == 4
    assert fig.data[1].name == "Matrix-F"


def test_draw_matrix_without_calc_f() -> None:
    data_h = np.ones((3, 4))
    track = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    leaps = np.ones((3, 4))
    fig = lg.drawMatrix(data_h, False, [], track, leaps)
    assert len(fig.data) == 3


def test_draw_matrix_leaps_are_outlined_markers() -> None:
    data_h = np.ones((3, 4))
    track = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    leaps = np.array(
        [
            [np.nan, 2.0, np.nan, np.nan],
            [1.0, np.nan, np.nan, 2.0],
            [np.nan, np.nan, 1.0, np.nan],
        ]
    )
    fig = lg.drawMatrix(data_h, False, [], track, leaps)
    trace = fig.data[lg.matrix_trace_index(False, "leaps") - lg.WAVE_TRACE_COUNT]
    assert trace.type == "scatter"
    assert trace.uid == "leaps"
    assert trace.name == "Leaps map"
    assert trace.marker.symbol == "square-open"
    assert list(trace.x) == [1, 0, 3, 2]
    assert list(trace.y) == [0, 1, 1, 2]
    assert list(trace.marker.color) == [2.0, 1.0, 2.0, 1.0]
    assert trace.marker.cmin == 1
    assert trace.marker.cmax == 2


def test_create_combined_subplot_keeps_titles() -> None:
    rows, deep = 6, 3
    data_h = np.ones((deep, rows))
    diff_waves = np.ones((rows, deep), dtype=int)
    matrix_levels = np.ones((rows, deep), dtype=int)
    levels_fft = {
        i: {"fft_y": np.zeros((2, rows))} for i in range(deep)
    }
    track = np.array([[0, rows - 1], [0, 0]])
    fig = lg.createCombinedSubplot(
        data_h,
        False,
        [],
        track,
        0,
        np.ones((deep, rows)),
        levels_fft,
        diff_waves,
        matrix_levels,
        np.array([2]),
        [0.5, 0.5],
        1,
        0,
    )
    assert len(fig.data) == 7
    titles = [annotation.text for annotation in fig.layout.annotations]
    assert "Events Depth Levels" in titles
    assert "Tracks Matrix" in titles


def test_draw_chances_bar() -> None:
    fig = lg.drawChancesBar([1, 2, 3], 3, 1)
    assert len(fig.data) == 1
    assert list(fig.data[0].y) == [1, 2, 3]
    shapes = fig.layout.shapes
    assert len(shapes) == 1
    assert shapes[0].fillcolor == "rgba(255,255,255,0.22)"
    assert shapes[0].y0 == 0.5
    assert shapes[0].y1 == 1.5


def test_draw_chances_bar_other_winners() -> None:
    fig = lg.drawChancesBar([1, 2, 3], 3, 1, [2, 3])
    shapes = fig.layout.shapes
    assert len(shapes) == 3
    assert [shape.y0 for shape in shapes] == [1.5, 2.5, 0.5]
    assert shapes[0].fillcolor == "rgba(255,214,102,0.18)"
    assert shapes[1].fillcolor == "rgba(255,214,102,0.18)"
    assert shapes[2].fillcolor == "rgba(255,255,255,0.22)"


def test_draw_chances_bar_bands_off_uses_lines() -> None:
    fig = lg.drawChancesBar([1, 2, 3], 3, 1, [2, 3], show_bands=False)
    shapes = fig.layout.shapes
    assert len(shapes) == 3
    assert shapes[0].line.color == "rgba(255,214,102,0.5)"
    assert shapes[2].line.color == "white"


def test_draw_chances_bar_gate_dims_below() -> None:
    fig = lg.drawChancesBar([10, 20, 30], 3, gate=40.0, dim_below=True)
    colors = fig.data[0].marker.color
    assert colors[0] == "rgba(120,120,120,0.35)"
    assert colors[1] == "rgba(120,120,120,0.35)"
    assert colors[2] == "#636EFA"
    gate_shapes = [shape for shape in fig.layout.shapes if shape.x0 == 40.0]
    assert gate_shapes and gate_shapes[0].line.dash == "dash"


def test_draw_chances_bar_hides_numbers() -> None:
    fig = lg.drawChancesBar([1, 2, 3], 3, 1, show_numbers=False)
    assert fig.layout.yaxis.showticklabels is False
    assert list(fig.layout.yaxis.tickvals) == [0, 1, 2, 3]


def test_draw_chances_bar_off_tracks_dim_and_hide_labels() -> None:
    fig = lg.drawChancesBar([1, 2, 3], 3, 1, off_tracks=[2])
    colors = fig.data[0].marker.color
    assert colors[0] == "#636EFA"
    assert colors[1] == "rgba(120,120,120,0.35)"
    assert colors[2] == "#636EFA"
    assert list(fig.layout.yaxis.ticktext) == ["0", "1", "", "3"]


def test_draw_chances_bar_without_winner() -> None:
    fig = lg.drawChancesBar([1, 2, 3], 3)
    assert len(fig.layout.shapes or ()) == 0


def test_draw_chances_bar_autoscales_x() -> None:
    fig = lg.drawChancesBar([1, 2, 3], 3, 1)
    assert fig.layout.xaxis.autorange is True
    assert fig.layout.xaxis.range is None
    assert "autoscale" not in (fig.layout.modebar.remove or ())


def test_cell_shapes_cover_one_matrix_cell() -> None:
    shapes = lg.cell_shapes([[2, 3]])
    assert len(shapes) == 1
    shape = shapes[0]
    assert shape["type"] == "rect"
    assert shape["xref"] == "x2" and shape["yref"] == "y2"
    assert (shape["x0"], shape["x1"]) == (1.5, 2.5)
    assert (shape["y0"], shape["y1"]) == (2.5, 3.5)
    assert shape["fillcolor"] == "white"
    assert lg.cell_shapes([]) == []


def test_matrix_trace_index_without_calc_f() -> None:
    assert lg.matrix_trace_index(False, "matrix-h") == 4
    assert lg.matrix_trace_index(False, "track") == 5
    assert lg.matrix_trace_index(False, "leaps") == 6


def test_matrix_trace_index_with_calc_f() -> None:
    assert lg.matrix_trace_index(True, "matrix-h") == 4
    assert lg.matrix_trace_index(True, "matrix-f") == 5
    assert lg.matrix_trace_index(True, "track") == 6
    assert lg.matrix_trace_index(True, "leaps") == 7


def test_subplot_domains() -> None:
    top, bottom = lg.subplot_domains([0.5, 0.5])
    assert top == [0.525, 1.0]
    assert bottom == [0.0, 0.475]


def test_combined_subplot_uirevision_and_uids() -> None:
    rows, deep = 6, 3
    data_h = np.ones((deep, rows))
    diff_waves = np.ones((rows, deep), dtype=int)
    matrix_levels = np.ones((rows, deep), dtype=int)
    levels_fft = {i: {"fft_y": np.zeros((2, rows))} for i in range(deep)}
    track = np.array([[0, rows - 1], [0, 0]])
    fig = lg.createCombinedSubplot(
        data_h,
        False,
        [],
        track,
        0,
        np.ones((deep, rows)),
        levels_fft,
        diff_waves,
        matrix_levels,
        np.array([2]),
        [0.5, 0.5],
        1,
        0,
        "window-key",
    )
    assert fig.layout.uirevision == "window-key"
    leaps = fig.data[lg.matrix_trace_index(False, "leaps")]
    assert leaps.xaxis == lg.LEAPS_XAXIS and leaps.yaxis == "y2"
    assert fig.data[lg.matrix_trace_index(False, "track")].xaxis == "x2"
    overlay = fig.layout.xaxis3
    assert overlay.matches == "x2" and overlay.overlaying == "x2"
    assert overlay.visible is False
    assert [trace.uid for trace in fig.data] == [
        "waves-fft-pos",
        "waves-fft-neg",
        "waves-w1",
        "waves-w2",
        "matrix-h",
        "track",
        "leaps",
    ]


def _combined_figure(**kwargs) -> object:
    rows, deep = 6, 3
    params = dict(
        data_h=np.ones((deep, rows)),
        calcF=False,
        data_f=[],
        track=np.array([[0, rows - 1], [0, 0]]),
        track_num=0,
        leaps=np.ones((deep, rows)),
        levels_fft={i: {"fft_y": np.zeros((2, rows))} for i in range(deep)},
        diff_waves=np.ones((rows, deep), dtype=int),
        matrix_waves=np.ones((rows, deep), dtype=int),
        track_zones=np.array([2]),
        subplots_balance=[0.5, 0.5],
        deep=1,
        deep_mode=0,
    )
    params.update(kwargs)
    return lg.createCombinedSubplot(**params)


def test_combined_subplot_syncs_hover_across_rows() -> None:
    fig = _combined_figure()
    assert fig.layout.hovermode == "x unified"
    assert fig.layout.hoversubplots == "axis"
    assert fig.layout.spikedistance == -1


def test_combined_subplot_zone_labels_use_marker_names() -> None:
    fig = _combined_figure(zone_labels=["M4"])
    texts = [annotation.text for annotation in fig.layout.annotations]
    assert "#1:M4" in texts
    assert "#1:x2" not in texts


def test_section_layout_three_rows() -> None:
    sections = lg.DEFAULT_SECTIONS + (
        lg.SectionSpec("extra", "Extra", xaxis="x4", yaxis="y4"),
    )
    domains = lg.section_layout(sections, [1, 1, 1])
    assert domains["waves"][1] == 1.0
    assert domains["extra"][0] == 0.0
    assert domains["matrix"][0] > domains["extra"][1]


def test_section_layout_collapsed_row_has_zero_height() -> None:
    domains = lg.section_layout(
        lg.DEFAULT_SECTIONS, [0.5, 0.5], collapsed=("waves",)
    )
    assert domains["waves"] == [0.0, 0.0]
    assert domains["matrix"] == [0.0, 1.0]


def test_combined_subplot_collapsed_section_hides_title() -> None:
    fig = _combined_figure(collapsed=("waves",))
    assert list(fig.layout.yaxis.domain) == [0.0, 0.0]
    assert fig.layout.yaxis.visible is False
    assert fig.layout.annotations[0].text == ""
    assert fig.layout.annotations[1].text == "Tracks Matrix"


def test_trace_index_map_matches_matrix_trace_index() -> None:
    mapping = lg.trace_index_map(True)
    assert mapping["waves-w1"] == 2
    assert mapping["matrix-f"] == lg.matrix_trace_index(True, "matrix-f")
    assert mapping["leaps"] == lg.matrix_trace_index(True, "leaps")


def test_draw_prognosis_chart_lines_and_zones() -> None:
    series = pd.DataFrame(
        {
            "hist_back": [1, 2, 3, 1, 2, 3],
            "order": [1, 1, 1, 2, 2, 2],
            "track": [1, 1, 1, 2, 2, 2],
            "gap": [0, 1, 3, 0, 1, 3],
            "track_len": [2, 1, 0, 2, 1, 0],
            "freq_class": ["repeated", "very_frequent", "very_rare"] * 2,
            "repeated": [True, False, False] * 2,
            "display_class": ["repeated", "very_frequent", "very_rare"] * 2,
        }
    )
    fig = lg.drawPrognosisChart(series, 2, 2)
    assert len(fig.data) == 4
    bars = [trace for trace in fig.data if trace.type == "bar"]
    lines = [trace for trace in fig.data if trace.type == "scatter"]
    assert [trace.name for trace in bars] == ["ord: 1 deep", "ord: 2 deep"]
    assert [trace.name for trace in lines] == ["ord: 1", "ord: 2"]
    assert list(bars[0].y) == [2.0, 1.0, 0.0]
    assert list(bars[0].customdata) == [2, 1, 0]
    assert bars[0].yaxis == "y2"
    assert bars[0].marker.color == lines[0].line.color
    assert bars[0].opacity == 0.3
    assert fig.layout.barmode == "overlay"
    assert fig.layout.yaxis2.overlaying == "y"
    assert fig.layout.yaxis2.side == "right"
    assert fig.layout.yaxis2.rangemode == "tozero"
    assert list(lines[0].y) == [0.0, 1.0, 2.0]
    assert fig.layout.hovermode == "x unified"
    assert lines[0].customdata[0][0] == "повтор"
    assert lines[0].customdata[0][1] == 0
    assert lines[0].customdata[0][2] == 2
    shapes = fig.layout.shapes
    assert len(shapes) == 2
    # Only the repeat/very-frequent boundary (between gap 0 and 1) is below
    # max_gap = 3.
    assert shapes[0].y0 == pytest.approx(np.log2(1.5))
    assert fig.layout.annotations[0].text == "повтор (0)"
    assert shapes[1].x0 == 2
    assert list(fig.layout.yaxis.ticktext) == ["0", "1", "2", "3"]


def test_draw_prognosis_chart_legend_groups_sync_deep_layers() -> None:
    series = pd.DataFrame(
        {
            "hist_back": [1, 2, 1, 2],
            "order": [1, 1, 2, 2],
            "track": [1, 1, 2, 2],
            "gap": [0, 5, 1, 7],
            "track_len": [3, 2, 4, 1],
            "freq_class": ["repeated", "very_frequent"] * 2,
            "repeated": [True, False] * 2,
            "display_class": ["repeated", "very_frequent"] * 2,
        }
    )
    fig = lg.drawPrognosisChart(series, 1, 2, 1, 2)
    bars = [trace for trace in fig.data if trace.type == "bar"]
    lines = [trace for trace in fig.data if trace.type == "scatter"]
    assert [trace.legendgroup for trace in bars] == ["ord1", "ord2"]
    assert [trace.legendgroup for trace in lines] == ["ord1", "ord2"]
    assert all(trace.showlegend is False for trace in bars)
    assert fig.layout.legend.groupclick == "togglegroup"
    assert list(bars[1].y) == [4.0, 1.0]


def test_draw_prognosis_chart_empty() -> None:
    fig = lg.drawPrognosisChart(pd.DataFrame(), 1, 4)
    assert len(fig.data) == 0
    assert "Нет данных для графика" in fig.layout.title.text


def test_draw_dynamics_chart_has_favourability_curves() -> None:
    frame = pd.DataFrame(
        {
            "hist_back": [100, 90, 80, 70],
            "orderliness": [0.5, 0.55, 0.6, 0.58],
            "coverage": [0.0, 1.0, 0.0, 1.0],
            "comochek_share": [0.5, 0.55, 0.6, 0.6],
            "relative_order": [0.4, 0.5, 0.6, 0.55],
            "zone": [0.0, 0.0, 1.0, 1.0],
            "rank_score": [0.4, 0.6, 0.5, 0.7],
        }
    )
    fig = lg.drawDynamicsChart(frame, title="test")
    assert len(fig.data) == 6
    assert fig.layout.title.text == "test"
    assert "окно" in fig.layout.xaxis.title.text
