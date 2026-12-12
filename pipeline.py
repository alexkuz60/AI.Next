from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import config
import libcore as lc
import libdatas as ld
import libgraphs as lg


@dataclass(slots=True)
class CoreResult:
    matrix_size: int
    max_nums: int
    track_num: int
    deep_mode: int
    calc_f: bool
    mark_tracks: np.ndarray
    sum_tracks: np.ndarray
    track_max_deep: np.ndarray
    passport_h: np.ndarray
    tracks_points: list[np.ndarray]
    leap_points: list[np.ndarray]
    heatmap_leaps: np.ndarray
    leaps_zones: list[np.ndarray]
    matrix_levels: np.ndarray
    diff_waves: np.ndarray
    levels_fft: dict[int, dict[str, np.ndarray]]
    chances: list[float]
    homo_chances: list[float]
    mr_table: pd.DataFrame
    marker_occurrences: list[lc.MarkerOccurrence]
    matrix_h: np.ndarray
    matrix_f: np.ndarray | list
    calc_time: float


def compute_core(
    order_data: np.ndarray,
    matrix_size: int,
    max_nums: int,
    track_num: int,
    deep_mode: int,
    calc_f: bool = False,
    marker_resolver: Callable[[lc.MarkerKey], lc.MarkerRef] | None = None,
    with_fft: bool = True,
    off_tracks: Sequence[int] = (),
) -> CoreResult:
    """Compute all numeric data for one matrix window (no Plotly figures).

    ``with_fft=False`` skips the FFT preparation used only by the wave plot;
    the marker collection path does not need it.  ``off_tracks`` (1-based)
    thins the matrix: disabled tracks are dropped before every downstream
    computation.
    """
    start = time.perf_counter()

    mark_tracks, sum_tracks = ld.calcAllTracks(
        order_data, matrix_size, max_nums, off_tracks
    )
    max_deep = int(np.max(sum_tracks)) + 1
    active = ld.active_tracks(max_nums, off_tracks)

    passport_h = ld.calcPassport(sum_tracks[:, active], max_deep)
    tracks_points, leap_points = ld.extract_all_tracks(mark_tracks, sum_tracks)
    heatmap_leaps, leaps_zones = ld.calcLeapPoints(passport_h, leap_points)
    matrix_levels, diff_waves = ld.calcWavesForDeepLevels(passport_h, max_deep)
    levels_fft = ld.prepare_wave_fft_data(matrix_levels) if with_fft else {}
    prognosis = ld.matchPrognosis(
        diff_waves, matrix_levels, leaps_zones, max_nums, marker_resolver
    )

    matrix_h = np.where(passport_h == 0, np.nan, passport_h.astype(float)).T
    matrix_f = (
        ld.calcInverseMatrix(
            order_data[::-1], matrix_size, max_nums, max_deep, off_tracks
        )
        if calc_f
        else []
    )

    return CoreResult(
        matrix_size=matrix_size,
        max_nums=max_nums,
        track_num=track_num,
        deep_mode=deep_mode,
        calc_f=bool(calc_f),
        mark_tracks=mark_tracks,
        sum_tracks=sum_tracks,
        track_max_deep=sum_tracks[-1, :],
        passport_h=passport_h,
        tracks_points=tracks_points,
        leap_points=leap_points,
        heatmap_leaps=heatmap_leaps,
        leaps_zones=leaps_zones,
        matrix_levels=matrix_levels,
        diff_waves=diff_waves,
        levels_fft=levels_fft,
        chances=prognosis.chances,
        homo_chances=ld.homo_chances(
            sum_tracks, count=config.HOMO_MAXIMA, off_tracks=off_tracks
        ),
        mr_table=prognosis.mr_table,
        marker_occurrences=prognosis.occurrences,
        matrix_h=matrix_h,
        matrix_f=matrix_f,
        calc_time=time.perf_counter() - start,
    )


def compute_chances(
    order_data: np.ndarray,
    matrix_size: int,
    max_nums: int,
    off_tracks: Sequence[int] = (),
) -> tuple[list[float], np.ndarray]:
    """Test-Marker chances and the cumulative table of one matrix window.

    A light version of :func:`compute_core` for the per-order totals of the
    chances figure: no FFT, no inverse matrix, no marker table.
    """
    mark_tracks, sum_tracks = ld.calcAllTracks(
        order_data, matrix_size, max_nums, off_tracks
    )
    max_deep = int(np.max(sum_tracks)) + 1
    passport_h = ld.calcPassport(
        sum_tracks[:, ld.active_tracks(max_nums, off_tracks)], max_deep
    )
    _, leap_points = ld.extract_all_tracks(mark_tracks, sum_tracks)
    _, leaps_zones = ld.calcLeapPoints(passport_h, leap_points)
    matrix_levels, diff_waves = ld.calcWavesForDeepLevels(passport_h, max_deep)
    prognosis = ld.matchPrognosis(
        diff_waves, matrix_levels, leaps_zones, max_nums, with_table=False
    )
    return prognosis.chances, sum_tracks


PROGNOSIS_COLUMNS = (
    "hist_back",
    "order",
    "track",
    "gap",
    "track_len",
    "freq_class",
    "repeated",
    "display_class",
)


def compute_prognosis_series(
    data: np.ndarray,
    matrix_size: int,
    *,
    sorted_flag: bool = False,
    orders: int | None = None,
) -> pd.DataFrame:
    """Winner-track gap and frequency class for every matrix of the package.

    One row per ``hist_back`` and order.  ``hist_back`` runs from ``1`` to
    ``rows - matrix_size - 1``: the window is ``hist_back .. hist_back +
    matrix_size - 1`` and the winner sits in the row above it, so the deepest
    window still leaves that row inside the archive.  ``gap`` is the number of
    draws in the matrix window (``deep=0``) before the most recent appearance
    of the winner track, i.e. how long the number had not dropped; ``0`` is a
    repeat of the previous draw and ``matrix_size`` means it is absent from the
    window.
    ``freq_class``/``display_class`` classify ``gap`` with
    ``libcore.gap_freq_class`` so the class always agrees with the value.
    ``track_len`` is the number of appearances in the window.
    """
    data = np.asarray(data)
    if data.ndim != 2 or data.size == 0:
        return pd.DataFrame(columns=PROGNOSIS_COLUMNS)
    if sorted_flag:
        data = ld.apply_sort(data, True)

    rows, columns = data.shape
    m_size = max(2, min(int(matrix_size), rows - 1))
    if rows < 2 or m_size < 2:
        return pd.DataFrame(columns=PROGNOSIS_COLUMNS)

    max_nums = int(data.max())
    if max_nums < 1:
        return pd.DataFrame(columns=PROGNOSIS_COLUMNS)

    order_count = min(int(orders or columns), columns)
    hist_back = np.arange(1, rows - m_size)
    end = hist_back + m_size - 1
    track_ids = np.arange(1, max_nums + 1)
    row_ids = np.arange(rows)

    frames = []
    for order in range(order_count):
        values = data[:, order]
        marks = values[:, None] == track_ids[None, :]
        cumulative = np.cumsum(marks, axis=0)
        # Row 0 is the newest draw, so the most recent appearance inside the
        # window is the smallest row index >= hist_back: accumulate the
        # minimum from the bottom up.
        next_seen = np.minimum.accumulate(
            np.where(marks, row_ids[:, None], rows)[::-1], axis=0
        )[::-1]

        winner = data[hist_back - 1, order]
        track_index = winner - 1
        track_len = cumulative[end, track_index] - cumulative[hist_back - 1, track_index]
        first_index = next_seen[hist_back, track_index]
        gap = np.where(first_index <= end, first_index - hist_back, m_size)
        repeated = gap == 0
        freq_class = [lc.gap_freq_class(int(value)) for value in gap]

        frames.append(
            pd.DataFrame(
                {
                    "hist_back": hist_back,
                    "order": order + 1,
                    "track": winner,
                    "gap": gap,
                    "track_len": track_len,
                    "freq_class": freq_class,
                    "repeated": repeated,
                    "display_class": freq_class,
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=PROGNOSIS_COLUMNS)
    return pd.concat(frames, ignore_index=True)[list(PROGNOSIS_COLUMNS)]


def _normalized(values: Sequence[float]) -> np.ndarray:
    """Scale one method's chances to a unit sum so methods are comparable."""
    arr = np.asarray(values, dtype=float)
    total = float(arr.sum())
    return arr / total if total > 0 else arr


def chances_for_methods(
    chances: Sequence[float],
    sum_tracks: np.ndarray,
    methods: Sequence[str] = (ld.CHANCE_METHOD_TEST,),
    selected_cells: Sequence[Sequence[int]] = (),
    off_tracks: Sequence[int] = (),
) -> list[float]:
    """Sum the chances of the selected prognosis methods track by track.

    Every method is normalized to a unit sum before adding: Test-Marker raw
    scores sum to more than one (a track can hit several zones), while Homo's
    already sums to one, so without normalization Test-Marker would dominate.
    Disabled tracks are dropped from the picked-cells method.
    """
    total = np.zeros(len(chances), dtype=float)
    if ld.CHANCE_METHOD_TEST in methods:
        total += _normalized(chances)
    if ld.CHANCE_METHOD_HOMO in methods:
        total += _normalized(
            ld.homoPrognosis(sum_tracks, selected_cells, off_tracks)
        )
    return total.tolist()


def build_matrix_figure(
    core: CoreResult,
    subplots_balance: list[float],
    deep: int,
    uirevision: str | None = None,
    selected_cells: Sequence[Sequence[int]] = (),
) -> object:
    """Build the combined waves/matrix figure for a computed core."""
    if not core.levels_fft:
        raise ValueError("Нет данных для построения графика")
    deep = max(0, min(int(deep), len(core.levels_fft) - 1))
    track_num = max(0, min(core.track_num, len(core.tracks_points) - 1))
    zones = core.leaps_zones[track_num]
    zone_labels = lc.zone_marker_labels(core.marker_occurrences, track_num, len(zones))

    return lg.createCombinedSubplot(
        core.matrix_h,
        core.calc_f,
        core.matrix_f,
        core.tracks_points[track_num],
        track_num,
        core.heatmap_leaps,
        core.levels_fft,
        core.diff_waves,
        core.matrix_levels,
        zones,
        subplots_balance,
        deep,
        core.deep_mode,
        uirevision,
        selected_cells,
        zone_labels=zone_labels,
    )


def build_chances_figure(
    core: CoreResult,
    win_track: int | None = None,
    other_win_tracks: Sequence[int] = (),
    chances: Sequence[float] | None = None,
    gate: float | None = None,
    dim_below: bool = False,
    show_bands: bool = True,
    show_numbers: bool = True,
    off_tracks: Sequence[int] = (),
) -> object:
    """Build the prognosis bar figure for a computed core."""
    return lg.drawChancesBar(
        core.chances if chances is None else chances,
        core.max_nums,
        win_track,
        other_win_tracks,
        gate=gate,
        dim_below=dim_below,
        show_bands=show_bands,
        show_numbers=show_numbers,
        off_tracks=off_tracks,
    )


def build_figures(
    core: CoreResult,
    subplots_balance: list[float],
    deep: int,
    deep_mode: int | None = None,
    win_track: int | None = None,
    other_win_tracks: Sequence[int] = (),
    uirevision: str | None = None,
    selected_cells: Sequence[Sequence[int]] = (),
    chances: Sequence[float] | None = None,
) -> tuple[object, object]:
    """Build both figures for a computed core."""
    if deep_mode is not None and deep_mode != core.deep_mode:
        core = replace(core, deep_mode=deep_mode)
    return (
        build_matrix_figure(
            core, subplots_balance, deep, uirevision, selected_cells
        ),
        build_chances_figure(core, win_track, other_win_tracks, chances),
    )


def calcAllDatas(
    order_data: np.ndarray,
    matrix_size: int,
    max_nums: int,
    track_num: int,
    deep_mode: int,
    subplots_balance: list[float] | None = None,
    calc_f: bool = False,
    deep: int = 0,
    win_track: int | None = None,
    other_win_tracks: Sequence[int] = (),
) -> tuple[object, object, dict, pd.DataFrame, float]:
    """Backward-compatible pipeline entry point used by tests and scripts."""
    core = compute_core(order_data, matrix_size, max_nums, track_num, deep_mode, calc_f)
    fig_matrix, fig_chances = build_figures(
        core,
        subplots_balance or [0.5, 0.5],
        deep,
        deep_mode,
        win_track,
        other_win_tracks,
    )
    levels_store = {
        "diff_waves": core.diff_waves,
        "matrix_levels": core.matrix_levels,
        "levels_fft": core.levels_fft,
        "leaps_zones": core.leaps_zones,
    }
    return fig_matrix, fig_chances, levels_store, core.mr_table, core.calc_time
