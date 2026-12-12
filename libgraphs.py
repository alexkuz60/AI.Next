from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import libcore as lc

if TYPE_CHECKING:
    from numpy.typing import NDArray


WAVE_TRACE_COUNT = 4
LEAP_MARKER_SIZE = 12
LEAPS_XAXIS = "x3"
WAVE_TRACE_UIDS = ("waves-fft-pos", "waves-fft-neg", "waves-w1", "waves-w2")

PROGNOSIS_CLASS_LABELS = {
    "repeated": "повтор",
    "very_frequent": "очень часто",
    "normal": "норм",
    "rare": "редко",
    "very_rare": "очень редко",
    "unknown": "?",
}

PROGNOSIS_ORDER_COLORS = (
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
)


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


def drawChancesBar(
    chances: list[float],
    max_num: int,
    win_track: int | None = None,
    other_win_tracks: Sequence[int] = (),
    gate: float | None = None,
    dim_below: bool = False,
    show_bands: bool = True,
    show_numbers: bool = True,
    off_tracks: Sequence[int] = (),
) -> go.Figure:
    """Горизонтальная гистограмма вероятностей треков.

    ``win_track`` (номер трека, 1-based) рисуется белой линией, победители остальных
    ордеров — приглушёнными жёлтыми линиями.  ``gate`` рисует вертикальную линию
    гейта, ``dim_below`` затемняет столбцы ниже неё.  ``show_bands`` включает
    горизонтальные полосы выбранных чисел, ``show_numbers`` — подписи треков
    по оси Y.  ``off_tracks`` — выключенные треки: столбец гаснет, подпись
    скрывается.
    """
    prognosis = lc.chancesToPercentes(chances)
    nums = list(range(1, max_num + 1))
    fig = go.Figure(layout_template="plotly_dark")

    selected = [int(track) for track in other_win_tracks]
    if win_track is not None:
        selected.append(int(win_track))

    if show_bands:
        for track in other_win_tracks:
            fig.add_hrect(
                y0=int(track) - 0.5,
                y1=int(track) + 0.5,
                fillcolor="rgba(255,214,102,0.18)",
                line_width=0,
                layer="below",
            )
        if win_track is not None:
            fig.add_hrect(
                y0=int(win_track) - 0.5,
                y1=int(win_track) + 0.5,
                fillcolor="rgba(255,255,255,0.22)",
                line_width=0,
                layer="below",
            )
    else:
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

    if gate is not None:
        fig.add_vline(
            x=float(gate),
            line_color="rgba(255,255,255,0.75)",
            line_width=1,
            line_dash="dash",
            layer="above",
        )

    off = {int(track) for track in off_tracks}
    dim = dim_below and gate is not None
    colors = None
    if off or dim:
        colors = [
            "rgba(120,120,120,0.35)"
            if track in off or (dim and value < float(gate))
            else "#636EFA"
            for track, value in zip(nums, prognosis, strict=True)
        ]

    fig.add_bar(
        x=prognosis,
        y=nums,
        orientation="h",
        marker=dict(color=colors) if colors is not None else None,
    )

    tickvals = list(range(max_num + 1))
    ticktext = ["" if track in off else str(track) for track in tickvals]
    fig.update_layout(
        clickmode="event+select",
        hovermode="x unified",
        hoversort="value ascending",
        uirevision="chances",
        height=max_num * 18 + 30,
        margin=dict(t=40, l=10, r=10, b=10),
        xaxis=dict(
            autorange=True,
            showgrid=True,
            showspikes=True,
            spikemode="across",
        ),
        yaxis=dict(
            showgrid=True,
            tickvals=tickvals,
            ticktext=ticktext,
            showticklabels=show_numbers,
        ),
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


def drawDynamicsChart(
    df: pd.DataFrame,
    title: str = "",
    window: int = 100,
) -> go.Figure:
    """Curves of forecast favourability for a dense matrix package."""
    fig = go.Figure(layout_template="plotly_dark")
    if df is None or df.empty:
        fig.update_layout(
            title="Нет данных динамики",
            height=340,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        return fig

    frame = df.sort_values("hist_back", ascending=False).copy()
    x = float(frame["hist_back"].max()) - frame["hist_back"].astype(float)
    specs = (
        ("orderliness", "упорядоченность (1-entropy)", "rgba(99,199,255,1)", None),
        ("coverage", "top-5 coverage h=2", "rgba(255,159,64,1)", None),
        ("comochek_share", "доля комочка", "rgba(120,220,120,1)", "dot"),
        ("relative_order", "relative_order M", "rgba(255,214,102,1)", None),
        ("zone", "зона", "rgba(190,140,255,0.9)", "dash"),
        ("rank_score", "реализованный rank-score", "rgba(255,99,132,1)", "dot"),
    )
    for column, label, color, dash in specs:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        values = values.rolling(max(1, int(window)), min_periods=1).mean()
        fig.add_scatter(
            x=x,
            y=values,
            mode="lines",
            name=label,
            line=dict(color=color, width=2, dash=dash),
            hovertemplate=(
                f"{label}<br>hist_back=%{{customdata}}<br>"
                "значение=%{y:.3f}<extra></extra>"
            ),
            customdata=frame["hist_back"],
        )
    fig.update_layout(
        title=dict(
            text=title or "Благоприятность прогноза, скользящее среднее",
            x=0.01,
            y=0.97,
        ),
        height=360,
        margin=dict(t=60, l=10, r=10, b=10),
        xaxis=dict(title="окно (старые → новые)", showgrid=True),
        yaxis=dict(title="0..1", range=[-0.02, 1.02], showgrid=True),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0),
        hovermode="x unified",
        modebar=dict(
            remove=[
                "toimage", "pan", "select", "lasso",
                "zoom", "zoomin", "zoomout", "logomark",
            ]
        ),
    )
    return fig


def drawPrognosisChart(
    series: pd.DataFrame,
    current_hist_back: int = 0,
    orders: int = 0,
    hist_from: int | None = None,
    hist_to: int | None = None,
) -> go.Figure:
    """Gap and max depth of the winner track by ``hist_back``, per order.

    ``gap`` is the number of draws since the winner track last appeared in the
    matrix window; ``track_len`` is its ``max_deep``, the number of appearances
    in the window.  Each order gets a line for the gap on the left log axis
    and a translucent bar for the max depth in the same order colour on its
    own linear right axis, so the two scales do not fight each other.  Bars
    share the legend group of their order line, so the legend toggle of
    ``ord: N`` switches the line and its deep layer together.
    Horizontal dotted lines mark the frequency-class
    zones, and the current window is a yellow vertical line.
    ``hist_from``/``hist_to`` pin the visible window so the chart shows only
    the collected package of matrices.
    """
    fig = go.Figure(layout_template="plotly_dark")
    if series is None or series.empty:
        title = "Нет данных для графика"
        if orders:
            title = f"{title} (ордеров {int(orders)})"
        fig.update_layout(
            title=title,
            height=320,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        return fig

    max_gap = max(1, int(series["gap"].max()))
    y_max = float(np.log2(max_gap + 1))
    order_ids = sorted(series["order"].unique())

    for order in order_ids:
        part = series[series["order"] == order].sort_values("hist_back")
        color = PROGNOSIS_ORDER_COLORS[(int(order) - 1) % len(PROGNOSIS_ORDER_COLORS)]
        fig.add_bar(
            x=part["hist_back"],
            y=part["track_len"].to_numpy(dtype=float),
            name=f"ord: {int(order)} deep",
            marker=dict(color=color, line=dict(width=0)),
            opacity=0.3,
            customdata=part["track_len"].tolist(),
            hovertemplate=f"ord {int(order)} · deep %{{customdata}}<extra></extra>",
            showlegend=False,
            legendgroup=f"ord{int(order)}",
            yaxis="y2",
        )

    for order in order_ids:
        part = series[series["order"] == order].sort_values("hist_back")
        color = PROGNOSIS_ORDER_COLORS[(int(order) - 1) % len(PROGNOSIS_ORDER_COLORS)]
        labels = [
            PROGNOSIS_CLASS_LABELS.get(str(value), str(value))
            for value in part["display_class"]
        ]
        customdata = list(
            zip(labels, part["gap"].tolist(), part["track_len"].tolist(), strict=True)
        )
        fig.add_scatter(
            x=part["hist_back"],
            y=np.log2(part["gap"].to_numpy(dtype=float) + 1.0),
            mode="lines+markers",
            name=f"ord: {int(order)}",
            legendgroup=f"ord{int(order)}",
            line=dict(color=color, width=1.5),
            marker=dict(size=4, color=color),
            customdata=customdata,
            hovertemplate=(
                f"ord {int(order)} · %{{customdata[0]}} (%{{customdata[1]}})"
                " · deep %{customdata[2]}<extra></extra>"
            ),
        )

    zone_font = dict(size=10, color="rgba(255,255,255,0.65)")
    for bound, name in lc.GAP_CLASS_BOUNDS:
        if bound >= max_gap:
            continue
        label = PROGNOSIS_CLASS_LABELS[name]
        line_y = float(np.log2(bound + 1.5))
        fig.add_hline(
            y=line_y,
            line=dict(color="rgba(255,255,255,0.25)", width=1, dash="dot"),
        )
        fig.add_annotation(
            x=0.5,
            y=line_y,
            xref="paper",
            yref="y",
            text=f"{label} (0)" if bound == 0 else f"{label} (≤{bound})",
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            yshift=2,
            bgcolor="rgba(17,17,17,0.72)",
            borderpad=2,
            font=zone_font,
        )
    last_bound = lc.GAP_CLASS_BOUNDS[-1][0]
    if max_gap > last_bound:
        fig.add_annotation(
            x=0.01,
            y=y_max,
            xref="paper",
            yref="y",
            text=f"{PROGNOSIS_CLASS_LABELS['very_rare']} (>{last_bound})",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=zone_font,
        )

    if current_hist_back and (
        int(series["hist_back"].min())
        <= int(current_hist_back)
        <= int(series["hist_back"].max())
    ):
        fig.add_vline(
            x=int(current_hist_back),
            line=dict(color="yellow", width=1, dash="dot"),
            annotation_text=f"h={int(current_hist_back)}",
            annotation_position="top",
            annotation_font=dict(size=10, color="yellow"),
        )

    tick_values = [value for value in (0, 1, 2, 3, 5, 10, 20, 30, 40, 60, 100, 200) if value <= max_gap]
    xaxis = dict(title="hist_back", showgrid=True, zeroline=False)
    if hist_from is not None and hist_to is not None and int(hist_to) > int(hist_from):
        xaxis["range"] = [int(hist_from), int(hist_to)]
    fig.update_layout(
        height=340,
        margin=dict(t=30, l=10, r=10, b=10),
        hovermode="x unified",
        uirevision="prognosis",
        barmode="overlay",
        bargap=0.3,
        xaxis=xaxis,
        yaxis=dict(
            title="gap, log2",
            showgrid=True,
            zeroline=False,
            range=[0, y_max + 0.4],
            tickmode="array",
            tickvals=[float(np.log2(value + 1)) for value in tick_values],
            ticktext=[str(value) for value in tick_values],
        ),
        yaxis2=dict(
            title="deep",
            overlaying="y",
            side="right",
            showgrid=False,
            zeroline=False,
            rangemode="tozero",
            showline=False,
            ticks="",
            tickfont=dict(size=10, color="rgba(255,255,255,0.55)"),
            title_font=dict(size=10, color="rgba(255,255,255,0.55)"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=9),
            groupclick="togglegroup",
        ),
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
    """Объединённый subplot: волны/FFT сверху, матрица снизу."""
    x_max = len(diff_waves)
    fft_y = levels_fft[deep]["fft_y"]
    domains = section_layout(DEFAULT_SECTIONS, subplots_balance, collapsed)
    matrix_visible = MATRIX_SECTION.key not in collapsed

    fig = go.Figure()
    for trace in wave_traces(diff_waves, matrix_waves, fft_y, deep, deep_mode):
        fig.add_trace(trace)
    for trace in matrix_traces(data_h, calcF, data_f, track, leaps):
        trace.xaxis = MATRIX_SECTION.xaxis
        trace.yaxis = MATRIX_SECTION.yaxis
        fig.add_trace(trace)

    # The range slider redraws every trace of its x axis with pixel-sized
    # markers; the leap outlines live on a hidden overlay axis that follows
    # x2 so the slider keeps showing only the matrix and the track.
    fig.update_traces(xaxis=LEAPS_XAXIS, selector=dict(uid="leaps"))

    fig.update_layout(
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
    )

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
    fig.update_layout(shapes=shapes, annotations=annotations)

    return fig
