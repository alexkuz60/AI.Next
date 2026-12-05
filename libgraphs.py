from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import libcore as lc

if TYPE_CHECKING:
    from numpy.typing import NDArray


WAVE_TRACE_COUNT = 4
LEAP_MARKER_SIZE = 12
LEAPS_XAXIS = "x3"


def matrix_trace_index(calc_f: bool, name: str) -> int:
    """Return the trace index of a matrix subplot trace.

    Wave traces always occupy the first ``WAVE_TRACE_COUNT`` slots; the matrix
    traces follow in a fixed order, with ``matrix-f`` present only when
    ``calc_f`` is enabled.
    """
    order = ["matrix-h"]
    if calc_f:
        order.append("matrix-f")
    order.extend(["track", "leaps"])
    try:
        return WAVE_TRACE_COUNT + order.index(name)
    except ValueError as exc:
        raise KeyError(name) from exc


def subplot_domains(
    balance: Sequence[float],
    vertical_spacing: float = 0.05,
) -> tuple[list[float], list[float]]:
    """Return the top and bottom y-axis domains of a two-row subplot."""
    total = float(sum(balance))
    if total <= 0:
        raise ValueError("subplot balance must be positive")
    available = 1.0 - vertical_spacing
    heights = [available * float(part) / total for part in balance]
    return [1.0 - heights[0], 1.0], [0.0, heights[1]]


def cell_shapes(cells: Sequence[Sequence[int]]) -> list[dict]:
    """White filled rectangles marking the matrix cells picked by the user.

    Cells are addressed as ``[x, deep]`` in matrix data coordinates, so the
    rectangle always covers exactly one heatmap cell at any zoom level.
    """
    return [
        dict(
            type="rect",
            x0=int(x) - 0.5,
            x1=int(x) + 0.5,
            y0=int(deep) - 0.5,
            y1=int(deep) + 0.5,
            xref="x2",
            yref="y2",
            fillcolor="white",
            line=dict(width=0),
            layer="above",
        )
        for x, deep in cells
    ]


def combined_shapes_annotations(
    diff_waves: NDArray[np.int_],
    matrix_levels: NDArray[np.int_],
    track_zones: NDArray[np.int_],
    deep: int,
    deep_mode: int,
    row2_top: float,
    selected_cells: Sequence[Sequence[int]] = (),
) -> tuple[list[dict], list[dict]]:
    """Build shapes and annotations for the combined waves/matrix figure.

    Used both by the full figure build and by partial ``Patch`` updates so the
    two paths cannot drift apart.
    """
    y_min, y_max = lc.calcWavesMinMax(diff_waves, matrix_levels, deep, deep_mode)
    shapes, annotations = lc.createShapesAndAnnotations(track_zones, y_min, y_max)
    shapes = list(shapes)
    shapes.append(
        dict(
            type="line",
            x0=0,
            x1=1,
            xref="x2 domain",
            y0=deep,
            y1=deep,
            yref="y2",
            line=dict(color="yellow", dash="dot"),
            opacity=0.5,
        )
    )
    shapes.extend(cell_shapes(selected_cells))
    titles = [
        dict(
            text="Events Depth Levels",
            x=0.5,
            xanchor="center",
            xref="paper",
            y=1.0,
            yanchor="bottom",
            yref="paper",
            showarrow=False,
            font=dict(size=16),
        ),
        dict(
            text="Tracks Matrix",
            x=0.5,
            xanchor="center",
            xref="paper",
            y=row2_top,
            yanchor="bottom",
            yref="paper",
            showarrow=False,
            font=dict(size=16),
        ),
    ]
    return shapes, titles + list(annotations)


def drawDeepLevelWaves(
    w1: NDArray[np.int_],
    w2: NDArray[np.int_],
    fft_y: NDArray[np.floating],
    track_zones: NDArray[np.int_],
    deep: int,
    deep_mode: int,
) -> go.Figure:
    """График волн и FFT для выбранной глубины матрицы."""
    x_max = len(w1)
    diff_deep = lc.matchDiffDeep(deep, deep_mode)

    x_vals = np.arange(x_max)

    fig = go.Figure(
        data=[
            go.Bar(
                y=fft_y[0],
                marker_color="rgba(0,128,255,0.5)",
                name="FFT > 0",
                uid="waves-fft-pos",
            ),
            go.Bar(
                y=fft_y[1],
                marker_color="rgba(255,0,0,0.5)",
                name="FFT < 0",
                uid="waves-fft-neg",
            ),
            go.Scatter(
                x=x_vals,
                y=w1[:, diff_deep],
                mode="lines+markers",
                name="w1",
                uid="waves-w1",
                fill="tozeroy",
                fillcolor="rgba(255,0,127,0.15)",
                line=dict(color="red", shape="spline"),
            ),
            go.Scatter(
                x=x_vals,
                y=w2[:, deep],
                mode="lines+markers",
                name="w2",
                uid="waves-w2",
                fill="tozeroy",
                fillcolor="rgba(127,0,255,0.15)",
                line=dict(color="cyan", shape="spline"),
            ),
        ],
        layout=go.Layout(
            template="plotly_dark",
            title=f"Depth: {deep}",
            xaxis=dict(
                title="x",
                range=[-1, x_max + 1],
                showgrid=True,
                showspikes=True,
                spikemode="across",
                autorange=False,
            ),
            yaxis=dict(
                title="Wave value",
                showgrid=True,
                showspikes=True,
                spikemode="across",
            ),
            margin=dict(l=20, r=20, t=80, b=20),
            showlegend=False,
            height=500,
            hovermode="x unified",
            clickmode="event+select",
        ),
    )

    y_min, y_max = lc.calcWavesMinMax(w1, w2, deep, deep_mode)
    shapes, annotations = lc.createShapesAndAnnotations(track_zones, y_min, y_max)

    fig.update_yaxes(range=[y_min - 1, y_max + 1])
    fig.update_layout(shapes=shapes, annotations=annotations)

    return fig


def drawChancesBar(
    chances: list[float],
    max_num: int,
    win_track: int | None = None,
    other_win_tracks: Sequence[int] = (),
) -> go.Figure:
    """Горизонтальная гистограмма вероятностей треков.

    ``win_track`` (номер трека, 1-based) рисуется белой линией, победители остальных
    ордеров — приглушёнными жёлтыми линиями.
    """
    prognosis = lc.chancesToPercentes(chances)
    nums = list(range(1, max_num + 1))
    fig = go.Figure(layout_template="plotly_dark")

    for track in other_win_tracks:
        fig.add_hline(
            y=int(track),
            line_color="rgba(255,214,102,0.5)",
            line_width=1,
            line_dash="dot",
            layer="above",
        )
    if win_track is not None:
        fig.add_hline(
            y=int(win_track),
            line_color="white",
            line_width=2,
            layer="above",
        )

    fig.add_bar(
        x=prognosis,
        y=nums,
        orientation="h",
    )

    tickvals = list(range(max_num + 1))
    fig.update_layout(
        clickmode="event+select",
        hovermode="x unified",
        hoversort="value ascending",
        height=max_num * 18 + 30,
        margin=dict(t=40, l=10, r=10, b=10),
        xaxis=dict(
            autorange=True,
            showgrid=True,
            showspikes=True,
            spikemode="across",
        ),
        yaxis=dict(showgrid=True, tickvals=tickvals),
        modebar=dict(
            remove=[
                "toimage", "pan", "select", "lasso",
                "zoom", "zoomin", "zoomout", "logomark",
            ]
        ),
    )
    return fig


def drawFavChart(df: pd.DataFrame, top: int = 15) -> go.Figure:
    """Гистограмма благоприятности: превышение доли победителя над ожиданием."""
    fig = go.Figure(layout_template="plotly_dark")
    if df.empty:
        fig.update_layout(
            title="Нет данных для графика",
            height=320,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        return fig

    data = df.sort_values("excess", ascending=False).head(top).iloc[::-1]
    fig.add_bar(
        x=data["excess"],
        y=data["marker"],
        orientation="h",
        marker_color=[
            "rgba(255,99,99,0.85)" if value < 0 else "rgba(99,199,255,0.85)"
            for value in data["excess"]
        ],
        customdata=list(
            zip(
                data["winner_share"],
                data["expected_share"],
                data["matrices"],
                strict=True,
            )
        ),
        hovertemplate=(
            "%{y}<br>превышение: %{x:.2f} п.п.<br>"
            "доля: %{customdata[0]:.2f}%<br>ожидание: %{customdata[1]:.2f}%<br>"
            "матриц: %{customdata[2]}<extra></extra>"
        ),
    )
    fig.add_vline(x=0, line_color="rgba(255,255,255,0.4)", line_width=1)
    fig.update_layout(
        title=dict(text="Благоприятность маркеров, п.п.", x=0.01, y=0.97),
        height=max(320, len(data) * 22 + 90),
        margin=dict(t=60, l=10, r=10, b=10),
        xaxis=dict(title="п.п.", showgrid=True, zeroline=False),
        yaxis=dict(showgrid=False),
        bargap=0.25,
        modebar=dict(
            remove=[
                "toimage", "pan", "select", "lasso",
                "zoom", "zoomin", "zoomout", "logomark",
            ]
        ),
    )
    return fig


def drawDepthChart(df: pd.DataFrame, marker: str = "") -> go.Figure:
    """Доля победителя по глубинам истории для одного маркера."""
    fig = go.Figure(layout_template="plotly_dark")
    if df.empty:
        fig.update_layout(
            title="Нет данных по глубинам",
            height=320,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        return fig

    fig.add_scatter(
        x=df["bucket"],
        y=df["winner_share"],
        mode="lines+markers",
        name="доля победителя",
        line=dict(color="rgba(99,199,255,1)", width=2),
    )
    fig.add_scatter(
        x=df["bucket"],
        y=df["expected_share"],
        mode="lines",
        name="ожидание",
        line=dict(color="rgba(255,214,102,0.8)", width=1, dash="dot"),
    )
    fig.update_layout(
        title=dict(
            text=f"Глубины истории: {marker}" if marker else "Глубины истории",
            x=0.01,
            y=0.97,
        ),
        height=320,
        margin=dict(t=60, l=10, r=10, b=10),
        xaxis=dict(title="hist_back", showgrid=True),
        yaxis=dict(title="%", showgrid=True),
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
        modebar=dict(
            remove=[
                "toimage", "pan", "select", "lasso",
                "zoom", "zoomin", "zoomout", "logomark",
            ]
        ),
    )
    return fig


def draw3D(data: NDArray[np.floating]) -> go.Figure:
    """3D-поверхность матрицы событийных глубин."""
    fig = go.Figure()

    fig.add_surface(
        name="Matrix surface",
        z=data,
        opacity=0.75,
        connectgaps=False,
        showscale=True,
        showlegend=True,
    )

    fig.update_traces(
        contours_z=dict(
            show=True,
            usecolormap=True,
            highlightcolor="limegreen",
            project_z=True,
        )
    )

    fig.update_layout(
        template="plotly_dark",
        scene=dict(
            xaxis=dict(nticks=6),
            yaxis=dict(nticks=20),
            zaxis=dict(nticks=10),
            camera_eye=dict(x=1, y=0, z=0.4),
            aspectratio=dict(x=0.5, y=1.5, z=0.4),
        ),
    )

    return fig


def drawMatrix(
    data_h: NDArray[np.floating],
    calcF: bool,
    data_f: NDArray[np.floating] | list,
    track: NDArray[np.int_],
    leaps: NDArray[np.floating],
) -> go.Figure:
    """Комбинированная матрица: heatmap + треки + контуры точек переходов."""
    x_max = data_h.shape[1]
    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            z=data_h,
            xgap=1,
            ygap=1,
            hoverongaps=False,
            colorscale="Viridis",
            showscale=False,
            showlegend=True,
            name="Matrix-H",
            uid="matrix-h",
        )
    )

    if calcF and data_f is not None and len(data_f):
        fig.add_trace(
            go.Heatmap(
                z=data_f,
                xgap=1,
                ygap=1,
                hoverongaps=False,
                opacity=0.75,
                showscale=False,
                showlegend=True,
                name="Matrix-F",
                uid="matrix-f",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=track[0],
            y=track[1],
            mode="lines+markers",
            marker=dict(size=8),
            showlegend=True,
            name="Track #",
            uid="track",
        )
    )

    leap_rows, leap_cols = np.nonzero(~np.isnan(leaps))
    leap_values = leaps[leap_rows, leap_cols]
    leap_cmax = max(1.0, float(np.nanmax(leaps))) if leap_values.size else 1.0
    fig.add_trace(
        go.Scatter(
            x=leap_cols,
            y=leap_rows,
            mode="markers",
            marker=dict(
                symbol="square-open",
                size=LEAP_MARKER_SIZE,
                line=dict(width=2),
                color=leap_values,
                colorscale="rainbow",
                cmin=1,
                cmax=leap_cmax,
                showscale=False,
            ),
            hovertemplate="Track %{marker.color}<br>x=%{x}, deep=%{y}<extra></extra>",
            showlegend=True,
            name="Leaps map",
            uid="leaps",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        clickmode="event+select",
        hovermode="closest",
        margin=dict(t=20, l=20, r=20, b=20),
        legend=dict(
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            orientation="h",
        ),
        coloraxis_showscale=False,
    )

    axis_cfg = dict(
        showspikes=True,
        spikemode="across",
        showgrid=True,
        tick0=1,
        gridwidth=1,
        gridcolor="LightGrey",
        minor_dtick=0.2,
        minor_gridwidth=0.5,
        minor_gridcolor="rgba(0,0,0,0.1)",
        tickfont=dict(size=14),
    )

    fig.update_xaxes(range=[-1, x_max + 1], **axis_cfg)
    fig.update_yaxes(
        autorange="reversed",
        title_text="Events deep",
        title_font=dict(size=16),
        **axis_cfg,
    )

    return fig


def createCombinedSubplot(
    data_h: NDArray[np.floating],
    calcF: bool,
    data_f: NDArray[np.floating] | list,
    track: NDArray[np.int_],
    track_num: int,
    leaps: NDArray[np.floating],
    levels_fft: dict,
    diff_waves: NDArray[np.int_],
    matrix_waves: NDArray[np.int_],
    track_zones: NDArray[np.int_],
    subplots_balance: list[float],
    deep: int,
    deep_mode: int,
    uirevision: str | None = None,
    selected_cells: Sequence[Sequence[int]] = (),
) -> go.Figure:
    """Объединённый subplot: волны/FFT сверху, матрица снизу."""
    x_max = len(diff_waves)
    d = levels_fft[deep]
    fft_y = d["fft_y"]
    _, bottom_domain = subplot_domains(subplots_balance)

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=subplots_balance,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=["Events Depth Levels", "Tracks Matrix"],
    )

    # --- 1-я фигура: волны и FFT ---
    deep_fig = drawDeepLevelWaves(
        diff_waves, matrix_waves, fft_y, track_zones, deep, deep_mode
    )
    for trace in deep_fig.data:
        fig.add_trace(trace, row=1, col=1)

    fig.update_xaxes(
        title_text="x",
        range=[-1, x_max + 1],
        showgrid=True,
        showspikes=True,
        spikemode="across",
        autorange=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Wave value",
        showgrid=True,
        showspikes=True,
        spikemode="across",
        row=1,
        col=1,
    )

    # --- 2-я фигура: матрица ---
    matrix_fig = drawMatrix(data_h, calcF, data_f, track, leaps)

    for trace in matrix_fig.data:
        fig.add_trace(trace, row=2, col=1)

    # The range slider redraws every trace of its x axis with pixel-sized
    # markers; the leap outlines live on a hidden overlay axis that follows
    # x2 so the slider keeps showing only the matrix and the track.
    fig.update_traces(xaxis=LEAPS_XAXIS, selector=dict(uid="leaps"))
    fig.update_layout(
        {f"xaxis{LEAPS_XAXIS[1:]}": dict(matches="x2", overlaying="x2", visible=False)}
    )

    shapes, annotations = combined_shapes_annotations(
        diff_waves,
        matrix_waves,
        track_zones,
        deep,
        deep_mode,
        bottom_domain[1],
        selected_cells,
    )
    fig.update_layout(shapes=shapes, annotations=annotations)

    fig.update_layout(
        template="plotly_dark",
        height=900,
        margin=dict(t=40, l=20, r=20, b=40),
        legend=dict(
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            orientation="h",
        ),
        coloraxis_showscale=False,
        uirevision=uirevision,
    )

    axis_cfg = dict(
        showspikes=True,
        spikemode="across",
        showgrid=True,
        tickfont=dict(size=14),
    )

    fig.update_xaxes(
        range=[-1, x_max + 1],
        row=2,
        col=1,
        rangeslider=dict(visible=True, thickness=0.05),
        **axis_cfg,
    )
    fig.update_yaxes(
        autorange="reversed",
        title_text="Events deep",
        title_font=dict(size=16),
        row=2,
        col=1,
        **axis_cfg,
    )
    fig.update_yaxes(row=1, col=1, **axis_cfg)
    fig.update_xaxes(row=1, col=1, **axis_cfg)

    return fig
