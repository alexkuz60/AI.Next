from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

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
    marker_resolver: Callable[[np.ndarray], lc.MarkerRef] | None = None,
) -> CoreResult:
    """Compute all numeric data for one matrix window (no Plotly figures)."""
    start = time.perf_counter()

    mark_tracks, sum_tracks = ld.calcAllTracks(order_data, matrix_size, max_nums)
    max_deep = int(np.max(sum_tracks)) + 1

    passport_h = ld.calcPassport(sum_tracks, max_deep)
    tracks_points, leap_points = ld.extract_all_tracks(mark_tracks, sum_tracks)
    heatmap_leaps, leaps_zones = ld.calcLeapPoints(passport_h, leap_points)
    matrix_levels, diff_waves = ld.calcWavesForDeepLevels(passport_h, max_deep)
    levels_fft = ld.prepare_wave_fft_data(matrix_levels)
    prognosis = ld.matchPrognosis(
        diff_waves, matrix_levels, leaps_zones, max_nums, marker_resolver
    )

    matrix_h = np.where(passport_h == 0, np.nan, passport_h.astype(float)).T
    matrix_f = (
        ld.calcInverseMatrix(order_data[::-1], matrix_size, max_nums, max_deep)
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
) -> tuple[list[float], np.ndarray]:
    """Test-Marker chances and the cumulative table of one matrix window.

    A light version of :func:`compute_core` for the per-order totals of the
    chances figure: no FFT, no inverse matrix, no marker table.
    """
    mark_tracks, sum_tracks = ld.calcAllTracks(order_data, matrix_size, max_nums)
    max_deep = int(np.max(sum_tracks)) + 1
    passport_h = ld.calcPassport(sum_tracks, max_deep)
    _, leap_points = ld.extract_all_tracks(mark_tracks, sum_tracks)
    _, leaps_zones = ld.calcLeapPoints(passport_h, leap_points)
    matrix_levels, diff_waves = ld.calcWavesForDeepLevels(passport_h, max_deep)
    prognosis = ld.matchPrognosis(diff_waves, matrix_levels, leaps_zones, max_nums)
    return prognosis.chances, sum_tracks


def chances_for_methods(
    chances: Sequence[float],
    sum_tracks: np.ndarray,
    methods: Sequence[str] = (ld.CHANCE_METHOD_TEST,),
    selected_cells: Sequence[Sequence[int]] = (),
) -> list[float]:
    """Sum the chances of the selected prognosis methods track by track."""
    total = np.zeros(len(chances), dtype=float)
    if ld.CHANCE_METHOD_TEST in methods:
        total += np.asarray(chances, dtype=float)
    if ld.CHANCE_METHOD_HOMO in methods:
        total += np.asarray(ld.homoPrognosis(sum_tracks, selected_cells), dtype=float)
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
        core.leaps_zones[track_num],
        subplots_balance,
        deep,
        core.deep_mode,
        uirevision,
        selected_cells,
    )


def build_chances_figure(
    core: CoreResult,
    win_track: int | None = None,
    other_win_tracks: Sequence[int] = (),
    chances: Sequence[float] | None = None,
) -> object:
    """Build the prognosis bar figure for a computed core."""
    return lg.drawChancesBar(
        core.chances if chances is None else chances,
        core.max_nums,
        win_track,
        other_win_tracks,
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
