from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

import libcore as lc

if TYPE_CHECKING:
    from numpy.typing import NDArray


WAVE_TRACE_COUNT = 4
LEAP_MARKER_SIZE = 12
LEAPS_XAXIS = "x3"
WAVE_TRACE_UIDS = ("waves-fft-pos", "waves-fft-neg", "waves-w1", "waves-w2")


@dataclass(frozen=True, slots=True)
class SectionSpec:
    """One row of the combined figure: title, weight and Plotly axis ids."""

    key: str
    title: str
    weight: float = 1.0
    xaxis: str = "x"
    yaxis: str = "y"


WAVES_SECTION = SectionSpec("waves", "Events Depth Levels", xaxis="x", yaxis="y")
MATRIX_SECTION = SectionSpec("matrix", "Tracks Matrix", xaxis="x2", yaxis="y2")
DEFAULT_SECTIONS = (WAVES_SECTION, MATRIX_SECTION)


def axis_name(prefix: str, index: int) -> str:
    """Plotly layout key of an axis: ``yaxis``, ``yaxis2``, ``yaxis3``..."""
    return prefix if index == 0 else f"{prefix}{index + 1}"


def matrix_trace_uids(calc_f: bool) -> list[str]:
    """Trace uids of the matrix subplot in their fixed order."""
    uids = ["matrix-h"]
    if calc_f:
        uids.append("matrix-f")
    uids.extend(["track", "leaps"])
    return uids


def trace_index_map(calc_f: bool) -> dict[str, int]:
    """Map every trace uid of the combined figure to its data index."""
    uids = list(WAVE_TRACE_UIDS) + matrix_trace_uids(calc_f)
    return {uid: index for index, uid in enumerate(uids)}


def matrix_trace_index(calc_f: bool, name: str) -> int:
    """Return the trace index of a matrix subplot trace.

    Wave traces always occupy the first ``WAVE_TRACE_COUNT`` slots; the matrix
    traces follow in a fixed order, with ``matrix-f`` present only when
    ``calc_f`` is enabled.
    """
    try:
        return WAVE_TRACE_COUNT + matrix_trace_uids(calc_f).index(name)
    except ValueError as exc:
        raise KeyError(name) from exc


def section_layout(
    sections: Sequence[SectionSpec],
    weights: Sequence[float] | None = None,
    collapsed: Sequence[str] = (),
    vertical_spacing: float = 0.05,
) -> dict[str, list[float]]:
    """Return the y-axis domain of every section, top to bottom.

    Collapsed sections get a zero-height domain and take no vertical spacing.
    """
    hidden = set(collapsed)
    active = [spec for spec in sections if spec.key not in hidden]
    if not active:
        raise ValueError("at least one section must stay expanded")
    values = list(weights) if weights is not None else [spec.weight for spec in sections]
    if len(values) != len(sections):
        raise ValueError("weights must match the section count")
    by_key = {
        spec.key: float(value) for spec, value in zip(sections, values, strict=True)
    }
    total = sum(by_key[spec.key] for spec in active)
    if total <= 0:
        raise ValueError("subplot balance must be positive")
    available = 1.0 - vertical_spacing * (len(active) - 1)
    domains = {spec.key: [0.0, 0.0] for spec in sections}
    top = 1.0
    for spec in active:
        height = available * by_key[spec.key] / total
        bottom = top - height
        domains[spec.key] = [round(bottom, 12), round(top, 12)]
        top = bottom - vertical_spacing
    return domains


def subplot_domains(
    balance: Sequence[float],
    vertical_spacing: float = 0.05,
) -> tuple[list[float], list[float]]:
    """Return the top and bottom y-axis domains of a two-row subplot."""
    domains = section_layout(
        DEFAULT_SECTIONS, list(balance), vertical_spacing=vertical_spacing
    )
    return domains["waves"], domains["matrix"]


def section_annotations(
    sections: Sequence[SectionSpec],
    domains: dict[str, list[float]],
) -> list[dict]:
    """Row titles placed above their domains; collapsed rows get no text."""
    return [
        dict(
            text=spec.title if domains[spec.key][1] > domains[spec.key][0] else "",
            x=0.5,
            xanchor="center",
            xref="paper",
            y=domains[spec.key][1],
            yanchor="bottom",
            yref="paper",
            showarrow=False,
            font=dict(size=16),
        )
        for spec in sections
    ]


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
    titles: Sequence[dict] | None = None,
    zone_labels: Sequence[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build shapes and annotations for the combined waves/matrix figure.

    Used both by the full figure build and by partial ``Patch`` updates so the
    two paths cannot drift apart.  ``titles`` overrides the default two row
    titles when the figure is built from the section registry.
    """
    y_min, y_max = lc.calcWavesMinMax(diff_waves, matrix_levels, deep, deep_mode)
    shapes, annotations = lc.createShapesAndAnnotations(
        track_zones, y_min, y_max, zone_labels
    )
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
    if titles is None:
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
    return shapes, list(titles) + list(annotations)


def wave_traces(
    w1: NDArray[np.int_],
    w2: NDArray[np.int_],
    fft_y: NDArray[np.floating],
    deep: int,
    deep_mode: int,
) -> list:
    """Traces of the waves/FFT row, without any layout."""
    diff_deep = lc.matchDiffDeep(deep, deep_mode)
    x_vals = np.arange(len(w1))
    return [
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
    ]


def phase_traces(
    phase: NDArray[np.floating],
    amplitude: NDArray[np.floating],
    deep: int,
) -> list:
    """Phase and amplitude of one depth column, without any layout."""
    x_vals = np.arange(phase.shape[0])
    return [
        go.Scatter(
            x=x_vals,
            y=phase[:, deep],
            mode="lines",
            name="фаза",
            uid="phase-angle",
            line=dict(color="rgba(0,128,255,0.9)"),
        ),
        go.Scatter(
            x=x_vals,
            y=amplitude[:, deep],
            mode="lines",
            name="амплитуда",
            uid="phase-amplitude",
            yaxis="y2",
            line=dict(color="rgba(255,0,127,0.9)", dash="dot"),
        ),
    ]


def drawPhase(
    phase: NDArray[np.floating],
    amplitude: NDArray[np.floating],
    deep: int,
) -> go.Figure:
    """Фазовая картина и амплитуда выбранной глубины после детренда."""
    return go.Figure(
        data=phase_traces(phase, amplitude, deep),
        layout=go.Layout(
            title=f"Фаза и амплитуда, глубина {deep}",
            xaxis=dict(title="x"),
            yaxis=dict(title="фаза, рад"),
            yaxis2=dict(title="амплитуда", overlaying="y", side="right"),
            margin=dict(l=40, r=40, t=40, b=30),
        ),
    )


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

    fig = go.Figure(
        data=wave_traces(w1, w2, fft_y, deep, deep_mode),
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


def matrix_axis_config() -> dict:
    """Axis styling shared by the standalone matrix and the combined figure."""
    return dict(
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


def wave_axis_config() -> dict:
    """Axis styling of the waves/FFT row."""
    return dict(
        showspikes=True,
        spikemode="across",
        showgrid=True,
        tickfont=dict(size=14),
    )


def matrix_traces(
    data_h: NDArray[np.floating],
    calcF: bool,
    data_f: NDArray[np.floating] | list,
    track: NDArray[np.int_],
    leaps: NDArray[np.floating],
) -> list:
    """Traces of the matrix row: heatmaps, track and leap outlines."""
    traces = [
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
    ]

    if calcF and data_f is not None and len(data_f):
        traces.append(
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

    traces.append(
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
    traces.append(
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
            visible="legendonly",
        )
    )
    return traces


def drawMatrix(
    data_h: NDArray[np.floating],
    calcF: bool,
    data_f: NDArray[np.floating] | list,
    track: NDArray[np.int_],
    leaps: NDArray[np.floating],
) -> go.Figure:
    """Комбинированная матрица: heatmap + треки + контуры точек переходов."""
    x_max = data_h.shape[1]
    fig = go.Figure(data=matrix_traces(data_h, calcF, data_f, track, leaps))

    fig.update_layout(
        template="plotly_dark",
        clickmode="event+select",
        hovermode="closest",
        uirevision="matrix",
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

    axis_cfg = matrix_axis_config()

    fig.update_xaxes(range=[-1, x_max + 1], **axis_cfg)
    fig.update_yaxes(
        autorange="reversed",
        title_text="Events deep",
        title_font=dict(size=16),
        **axis_cfg,
    )

    return fig


def drawCandidateHistogram(
    counts: dict[int, int],
    max_nums: int,
) -> go.Figure:
    """Сколько раз каждое число было кандидатом в вырезке архива."""
    limit = max(int(max_nums), max(counts, default=0), 1)
    numbers = list(range(1, limit + 1))
    values = [int(counts.get(number, 0)) for number in numbers]
    return go.Figure(
        data=[
            go.Bar(
                x=numbers,
                y=values,
                marker_color="rgba(34,139,230,0.75)",
                hovertemplate="число %{x}: %{y}<extra></extra>",
                uid="archive-candidates",
            )
        ],
        layout=dict(
            template="plotly_dark",
            height=170,
            margin=dict(l=40, r=10, t=24, b=30),
            bargap=0.15,
            showlegend=False,
            xaxis=dict(title_text="число", dtick=1, tickfont=dict(size=9)),
            yaxis=dict(
                title_text="раз",
                rangemode="tozero",
                tickfont=dict(size=9),
            ),
        ),
    )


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
    collapsed: Sequence[str] = (),
    zone_labels: Sequence[str] | None = None,
) -> go.Figure:
    """Объединённый subplot: волны/FFT сверху, матрица снизу.

    Layout собирается одним словарём и передаётся в ``go.Figure``: каждый
    ``update_layout``/``update_traces`` проходит валидаторы Plotly и копирует
    вложенные структуры, а их было три подряд на каждую пересборку.
    """
    x_max = len(diff_waves)
    fft_y = levels_fft[deep]["fft_y"]
    domains = section_layout(DEFAULT_SECTIONS, subplots_balance, collapsed)
    matrix_visible = MATRIX_SECTION.key not in collapsed

    traces = wave_traces(diff_waves, matrix_waves, fft_y, deep, deep_mode)
    for trace in matrix_traces(data_h, calcF, data_f, track, leaps):
        trace.xaxis = MATRIX_SECTION.xaxis
        trace.yaxis = MATRIX_SECTION.yaxis
        traces.append(trace)

    # The range slider redraws every trace of its x axis with pixel-sized
    # markers; the leap outlines live on a hidden overlay axis that follows
    # x2 so the slider keeps showing only the matrix and the track.
    for trace in traces:
        if trace.uid == "leaps":
            trace.xaxis = LEAPS_XAXIS

    shapes, annotations = combined_shapes_annotations(
        diff_waves,
        matrix_waves,
        track_zones,
        deep,
        deep_mode,
        domains[MATRIX_SECTION.key][1],
        selected_cells,
        titles=section_annotations(DEFAULT_SECTIONS, domains),
        zone_labels=zone_labels,
    )

    return go.Figure(
        data=traces,
        layout=dict(
            template="plotly_dark",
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
            hovermode="x unified",
            hoversubplots="axis",
            spikedistance=-1,
            xaxis=dict(domain=[0, 1], anchor="y", matches="x2", **wave_axis_config()),
            yaxis=dict(
                domain=domains[WAVES_SECTION.key],
                anchor="x",
                visible=WAVES_SECTION.key not in collapsed,
                title_text="Wave value",
                **wave_axis_config(),
            ),
            xaxis2=dict(
                domain=[0, 1],
                anchor="y2",
                range=[-1, x_max + 1],
                autorange=False,
                rangeslider=dict(visible=matrix_visible, thickness=0.05),
                **matrix_axis_config(),
            ),
            yaxis2=dict(
                domain=domains[MATRIX_SECTION.key],
                anchor="x2",
                autorange="reversed",
                visible=matrix_visible,
                title_text="Events deep",
                title_font=dict(size=16),
                **matrix_axis_config(),
            ),
            xaxis3=dict(anchor="y2", matches="x2", overlaying="x2", visible=False),
            shapes=shapes,
            annotations=annotations,
        ),
    )
