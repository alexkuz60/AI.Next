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
    with_prognosis: bool = False,
    with_table: bool = True,
) -> CoreResult:
    """Compute all numeric data for one matrix window (no Plotly figures).

    ``order_data`` is a 1-D window of one order or a 2-D window of the group
    mode, where every number of a row adds one to its track.

    ``with_fft=False`` skips the FFT preparation used only by the wave plot.
    ``off_tracks`` (1-based) thins the matrix: disabled tracks are dropped
    before every downstream computation.  The marker prognosis is computed when
    a ``marker_resolver`` is supplied or ``with_prognosis`` is set, so the
    interactive path does not pay for the legacy marker scan.  ``with_table``
    keeps the legacy marker-name table for the journal builder; the interactive
    path passes ``False`` because it is ~9x cheaper and the table is unused.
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

    if marker_resolver is not None or with_prognosis:
        prognosis = ld.matchPrognosis(
            diff_waves,
            matrix_levels,
            leaps_zones,
            max_nums,
            marker_resolver,
            with_table=with_table,
        )
        chances = prognosis.chances
        homo_chances = ld.homo_chances(
            sum_tracks, count=config.HOMO_MAXIMA, off_tracks=off_tracks
        )
        mr_table = prognosis.mr_table
        marker_occurrences = prognosis.occurrences
    else:
        chances = []
        homo_chances = []
        mr_table = pd.DataFrame()
        marker_occurrences = []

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
        chances=chances,
        homo_chances=homo_chances,
        mr_table=mr_table,
        marker_occurrences=marker_occurrences,
        matrix_h=matrix_h,
        matrix_f=matrix_f,
        calc_time=time.perf_counter() - start,
    )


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
    )


def build_figures(
    core: CoreResult,
    subplots_balance: list[float],
    deep: int,
    deep_mode: int | None = None,
    uirevision: str | None = None,
    selected_cells: Sequence[Sequence[int]] = (),
) -> object:
    """Build the waves/matrix figure for a computed core."""
    if deep_mode is not None and deep_mode != core.deep_mode:
        core = replace(core, deep_mode=deep_mode)
    return build_matrix_figure(core, subplots_balance, deep, uirevision, selected_cells)


def calcAllDatas(
    order_data: np.ndarray,
    matrix_size: int,
    max_nums: int,
    track_num: int,
    deep_mode: int,
    subplots_balance: list[float] | None = None,
    calc_f: bool = False,
    deep: int = 0,
) -> tuple[object, dict, float]:
    """Backward-compatible pipeline entry point used by tests and scripts."""
    core = compute_core(order_data, matrix_size, max_nums, track_num, deep_mode, calc_f)
    fig_matrix = build_figures(
        core,
        subplots_balance or [0.5, 0.5],
        deep,
        deep_mode,
    )
    levels_store = {
        "diff_waves": core.diff_waves,
        "matrix_levels": core.matrix_levels,
        "levels_fft": core.levels_fft,
        "leaps_zones": core.leaps_zones,
    }
    return fig_matrix, levels_store, core.calc_time
