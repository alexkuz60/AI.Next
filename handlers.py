from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
from dash import Patch, no_update

import analyze_dynamics
import analyze_markers as am
import collect_markers
import config
import hints
import libcore as lc
import libdatas as ld
import libgraphs as lg
import pipeline
from layout import fileInfoCard, historyContent, mode_icon, mrTableData
from markers_store import MarkerStore, archive_digest
from state import (
    CalcCache,
    ChancesCache,
    FileEntry,
    FileStore,
    HistoryCache,
    PrognosisCache,
)

NO_UPDATE_15 = (no_update,) * 15

# Named outputs of the multi-output callbacks.  The order here is the only
# place that has to match the ``Output(...)`` declarations; every return uses
# ``outputs(spec, **values)`` so a missing value becomes ``no_update`` instead
# of shifting the following ones into the wrong component.
UPLOAD_OUTPUTS = (
    "matrix",
    "chances",
    "calc_store",
    "file_props",
    "order_data",
    "order_value",
    "track_data",
    "track_value",
    "info_card",
    "matrix_max",
    "matrix_value",
    "mr_table",
    "error_text",
    "error_style",
    "cells",
)

RECALC_OUTPUTS = (
    "matrix",
    "chances",
    "calc_store",
    "info_card",
    "mr_table",
    "track_data",
    "error_text",
    "error_style",
    "file_props",
    "cells",
    "gate_state",
)

NO_UPDATE_10 = (no_update,) * len(RECALC_OUTPUTS)

CLICK_OUTPUTS = ("matrix", "deep", "file_props", "cells")


def outputs(spec: Sequence[str], **values) -> tuple:
    """Build a multi-output tuple by name; unset names stay ``no_update``."""
    unknown = set(values) - set(spec)
    if unknown:
        raise KeyError(f"unknown outputs: {sorted(unknown)}")
    return tuple(values.get(name, no_update) for name in spec)

# Triggers that move the matrix window: the picked cells no longer apply.
CELL_RESET_TRIGGERS = ("id-hist-back",)


@dataclass(frozen=True, slots=True)
class WindowContext:
    """Winner tracks of one matrix window, shared by upload, recalc and chances."""

    win_tracks: list
    win_track: int | None
    other_win_tracks: list
    repeated_track: int | None


def window_context(
    data: np.ndarray,
    hist_back: int,
    order: int,
    orders: int,
    order_data: np.ndarray,
) -> WindowContext:
    """Winner track of every order plus the current order's first-track repeat."""
    win_tracks = [ld.winnerTrack(data, hist_back, idx) for idx in range(orders)]
    win_track = win_tracks[order] if order < len(win_tracks) else None
    other_win_tracks = [
        track for idx, track in enumerate(win_tracks) if idx != order and track is not None
    ]
    repeated_track = (
        win_track
        if win_track is not None and order_data.size and int(order_data[0]) == win_track
        else None
    )
    return WindowContext(win_tracks, win_track, other_win_tracks, repeated_track)


def _view_revision(
    file_props: dict,
    order: int,
    hist_back: int,
    matrix_size: int,
    sorted_flag: bool | None,
) -> str:
    """Stable Plotly ``uirevision`` key for one matrix window.

    Track, depth, balance and ``calc_f`` are deliberately excluded so zoom,
    pan and legend toggles survive those redraws.  A new window resets the view.
    """
    return (
        f"{file_props.get('upload_id')}:{order}:{hist_back}:"
        f"{matrix_size}:{int(bool(sorted_flag))}"
    )


def _layout_patch(balance: float, collapsed: Sequence[str] = ()) -> Patch:
    """Patch the row domains and titles for a new balance value."""
    domains = lg.section_layout(
        lg.DEFAULT_SECTIONS, [1.0 - balance, balance], collapsed
    )
    patch = Patch()
    for index, spec in enumerate(lg.DEFAULT_SECTIONS):
        patch["layout"][lg.axis_name("yaxis", index)]["domain"] = domains[spec.key]
        patch["layout"]["annotations"][index]["y"] = domains[spec.key][1]
        patch["layout"]["annotations"][index]["text"] = (
            "" if spec.key in collapsed else spec.title
        )
    return patch


def _zone_labels(core: pipeline.CoreResult, track_num: int) -> list[str]:
    """Marker names of all transition zones of the track."""
    zones = core.leaps_zones[track_num]
    return lc.zone_marker_labels(core.marker_occurrences, track_num, len(zones))


def _track_patch(
    core: pipeline.CoreResult,
    deep: int,
    track_num: int,
    balance: float,
    selected_cells: Sequence[Sequence[int]] = (),
) -> Patch:
    """Patch only the track trace and its transition-zone decorations."""
    patch = Patch()
    index = lg.trace_index_map(core.calc_f)["track"]
    track = core.tracks_points[track_num]
    patch["data"][index]["x"] = track[0].tolist()
    patch["data"][index]["y"] = track[1].tolist()
    _, bottom = lg.subplot_domains([1.0 - balance, balance])
    shapes, annotations = lg.combined_shapes_annotations(
        core.diff_waves,
        core.matrix_levels,
        core.leaps_zones[track_num],
        deep,
        core.deep_mode,
        bottom[1],
        selected_cells,
        zone_labels=_zone_labels(core, track_num),
    )
    patch["layout"]["shapes"] = shapes
    patch["layout"]["annotations"] = annotations
    return patch


def _deep_patch(
    core: pipeline.CoreResult,
    deep: int,
    track_num: int,
    balance: float,
    selected_cells: Sequence[Sequence[int]] = (),
) -> Patch:
    """Patch only the wave traces and depth-dependent decorations."""
    patch = Patch()
    index = lg.trace_index_map(core.calc_f)
    diff_deep = lc.matchDiffDeep(deep, core.deep_mode)
    fft_y = core.levels_fft[deep]["fft_y"]
    patch["data"][index["waves-fft-pos"]]["y"] = fft_y[0].tolist()
    patch["data"][index["waves-fft-neg"]]["y"] = fft_y[1].tolist()
    patch["data"][index["waves-w1"]]["y"] = core.diff_waves[:, diff_deep].tolist()
    patch["data"][index["waves-w2"]]["y"] = core.matrix_levels[:, deep].tolist()
    _, bottom = lg.subplot_domains([1.0 - balance, balance])
    shapes, annotations = lg.combined_shapes_annotations(
        core.diff_waves,
        core.matrix_levels,
        core.leaps_zones[track_num],
        deep,
        core.deep_mode,
        bottom[1],
        selected_cells,
        zone_labels=_zone_labels(core, track_num),
    )
    patch["layout"]["shapes"] = shapes
    patch["layout"]["annotations"] = annotations
    return patch


def _error(message: str) -> tuple[str, dict]:
    return message, {"display": "block"}


def _ok() -> tuple[str, dict]:
    return "", {"display": "none"}


def _prune_cells(
    cells: Sequence[Sequence[int]] | None,
    matrix_size: int,
    deep_count: int,
) -> list[list[int]]:
    """Drop picked cells that fall outside the current matrix window.

    Called on every redraw: shrinking the matrix size or the depth range
    removes the marks that no longer point at a real cell.
    """
    result: list[list[int]] = []
    for cell in cells or ():
        try:
            x, deep = int(cell[0]), int(cell[1])
        except (TypeError, ValueError, IndexError):
            continue
        if (
            0 <= x < matrix_size
            and 0 <= deep < deep_count
            and [x, deep] not in result
        ):
            result.append([x, deep])
    return result


def _cells_for_order(
    cell_store: dict | Sequence[Sequence[int]] | None,
    order: int,
) -> list[list[int]]:
    """Picked cells of one order (1-based) from the per-order cell store.

    A plain list is accepted as the cells of the current order, so a store
    written before the per-order layout still loads.
    """
    if isinstance(cell_store, dict):
        value = cell_store.get(str(int(order)), [])
    else:
        value = cell_store or []
    return [list(item) for item in value or ()]


def _cells_store(
    cell_store: dict | Sequence[Sequence[int]] | None,
    order: int,
    cells: Sequence[Sequence[int]],
) -> dict:
    """Write the cells of one order back into the per-order cell store."""
    store = dict(cell_store) if isinstance(cell_store, dict) else {}
    store[str(int(order))] = [list(item) for item in cells]
    return store


def _prune_cell_store(
    cell_store: dict | Sequence[Sequence[int]] | None,
    matrix_size: int,
    deep_count: int,
) -> dict:
    """Prune the picked cells of every order against the current window."""
    if not isinstance(cell_store, dict):
        return {}
    return {
        key: _prune_cells(value, matrix_size, deep_count)
        for key, value in cell_store.items()
    }


def _cell_patch(
    core: pipeline.CoreResult,
    deep: int,
    track_num: int,
    balance: float,
    cells: Sequence[Sequence[int]],
) -> Patch:
    """Patch only the shape layer that draws the picked matrix cells."""
    patch = Patch()
    _, bottom = lg.subplot_domains([1.0 - balance, balance])
    shapes, annotations = lg.combined_shapes_annotations(
        core.diff_waves,
        core.matrix_levels,
        core.leaps_zones[track_num],
        deep,
        core.deep_mode,
        bottom[1],
        cells,
        zone_labels=_zone_labels(core, track_num),
    )
    patch["layout"]["shapes"] = shapes
    patch["layout"]["annotations"] = annotations
    return patch


def _order_chances(
    entry: FileEntry,
    data: np.ndarray,
    upload_id: str | None,
    order: int,
    hist_back: int,
    matrix_size: int,
    sorted_flag: bool,
    chances_cache: ChancesCache | None,
    off_tracks: Sequence[int] = (),
) -> tuple[list[float], np.ndarray]:
    """Test-Marker chances of one order, cached per matrix window."""
    off = tuple(sorted({int(track) for track in (off_tracks or ())}))
    key = (
        upload_id,
        int(order),
        int(hist_back),
        int(matrix_size),
        bool(sorted_flag),
        off,
    )
    cached = chances_cache.get(key) if chances_cache is not None else None
    if cached is not None:
        return cached

    start = max(0, int(hist_back))
    stop = min(data.shape[0], start + int(matrix_size))
    order_data = data[start:stop, int(order)]
    value = pipeline.compute_chances(order_data, order_data.size, entry.nums, off)
    if chances_cache is not None:
        chances_cache.put(key, value)
    return value


def _chances_values(
    core: pipeline.CoreResult,
    methods: Sequence[str] | None,
    cell_store: dict | Sequence[Sequence[int]] | None,
    all_orders: bool,
    entry: FileEntry | None,
    upload_id: str | None,
    order: int,
    hist_back: int,
    matrix_size: int,
    sorted_flag: bool,
    chances_cache: ChancesCache | None,
    off_tracks: Sequence[int] = (),
) -> list[float]:
    """Chances of the selected methods, summed over tracks and optionally orders.

    Picked cells are stored per order, so the all-orders total uses each
    order's own cells instead of repeating the current order's marks.
    """
    picked = tuple(methods or (ld.CHANCE_METHOD_TEST,))
    if not all_orders or entry is None:
        return pipeline.chances_for_methods(
            core.chances,
            core.sum_tracks,
            picked,
            _cells_for_order(cell_store, order + 1),
            off_tracks,
        )

    data = entry.data_for(bool(sorted_flag))
    total = np.zeros(core.max_nums, dtype=float)
    for idx in range(entry.orders):
        chances, sum_tracks = _order_chances(
            entry,
            data,
            upload_id,
            idx,
            hist_back,
            matrix_size,
            sorted_flag,
            chances_cache,
            off_tracks,
        )
        total += np.asarray(
            pipeline.chances_for_methods(
                chances,
                sum_tracks,
                picked,
                _cells_for_order(cell_store, idx + 1),
                off_tracks,
            ),
            dtype=float,
        )
    return total.tolist()


def handle_chances(
    methods: Sequence[str] | None,
    all_orders: bool | None,
    selected_cells: Sequence[Sequence[int]] | None,
    calc_store: dict | None,
    sel_order: str | None,
    file_props: dict | None,
    hist_back: int | None,
    matrix_size: int | None,
    calc_cache: CalcCache,
    store: FileStore,
    chances_cache: ChancesCache | None = None,
    gate: float | None = None,
    dim_below: bool = False,
    show_bands: bool = True,
    show_numbers: bool = True,
    off_tracks: Sequence[int] = (),
) -> object:
    """Rebuild the chances figure for the selected methods and order scope."""
    if not calc_store or not file_props:
        return no_update

    core = calc_cache.get(calc_store.get("calc_id"))
    if core is None:
        return no_update

    entry = store.get(file_props.get("upload_id"))
    order = max(0, int(sel_order or 1) - 1)
    sorted_flag = bool(file_props.get("sorted", False))
    if entry is not None:
        order = min(order, entry.orders - 1)

    if entry is not None:
        win_ctx = window_context(
            entry.data_for(sorted_flag),
            int(hist_back or 0),
            order,
            entry.orders,
            np.array([]),
        )
        win_track = win_ctx.win_track
        other_win_tracks = win_ctx.other_win_tracks
    else:
        win_track = None
        other_win_tracks = []

    chances = _chances_values(
        core,
        methods,
        selected_cells,
        bool(all_orders),
        entry,
        file_props.get("upload_id"),
        order,
        int(hist_back or 0),
        int(matrix_size or core.matrix_size),
        sorted_flag,
        chances_cache,
        off_tracks=off_tracks,
    )
    return pipeline.build_chances_figure(
        core,
        win_track,
        other_win_tracks,
        chances,
        gate=gate,
        dim_below=dim_below,
        show_bands=show_bands,
        show_numbers=show_numbers,
        off_tracks=off_tracks,
    )


def handle_chances_gate(
    click_data: dict | None,
    current: dict | None,
    tolerance: float = 0.5,
) -> dict:
    """Toggle the chances gate or a single track from a plot click.

    A plain click sets the clicked x as the gate; a second click within
    ``tolerance`` percentage points clears it and removes the dimming.
    A Ctrl/Meta click toggles the track under the cursor and keeps the gate.
    """
    if not click_data:
        return no_update

    points = click_data.get("points") or []
    state = current or {}
    off = sorted({int(track) for track in (state.get("off") or [])})

    if click_data.get("ctrl"):
        track = click_data.get("track")
        if track is None and points:
            track = points[0].get("y")
        try:
            track = int(round(float(track)))
        except (TypeError, ValueError):
            return no_update
        if track < 1:
            return no_update
        off = [item for item in off if item != track] if track in off else off + [track]
        return {
            "gate": state.get("gate"),
            "dim": bool(state.get("dim")),
            "off": sorted(off),
        }

    value = click_data.get("x")
    if value is None and points:
        value = points[0].get("x")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return no_update

    gate = state.get("gate")
    if gate is not None and abs(value - float(gate)) <= tolerance:
        return {"gate": None, "dim": False, "off": off}
    return {"gate": value, "dim": True, "off": off}


def handle_track_options(
    gate_state: dict | None,
    file_props: dict | None,
    hist_back: int | None,
    sel_order: str | None,
    store: FileStore,
) -> object:
    """Track selector options that follow the thinned matrix.

    Tracks picked off on the chances figure are disabled in the header
    selector, so it cannot offer a track the matrix no longer contains.
    """
    if not file_props:
        return no_update
    entry = store.get(file_props.get("upload_id"))
    if entry is None:
        return no_update

    order = max(0, int(sel_order or 1) - 1)
    order = min(order, entry.orders - 1)
    win_ctx = window_context(
        entry.data_for(bool(file_props.get("sorted", False))),
        int(hist_back or 0),
        order,
        entry.orders,
        np.array([]),
    )
    off = (gate_state or {}).get("off") or ()
    return ld.setTrackList(0, entry.nums, int(hist_back or 0), win_ctx.win_track, off)


def _hint_components(cards: Sequence[hints.HintCard]) -> object:
    if not cards:
        return dmc.Text(
            "Подсказок нет для этого окна",
            size="xs",
            c="dimmed",
        )
    colors = {
        "blue": "blue",
        "cyan": "cyan",
        "violet": "violet",
        "orange": "orange",
        "gray": "gray",
    }
    return dmc.Stack(
        [
            dmc.Paper(
                [
                    dmc.Text(card.title, size="xs", fw=700, c=colors.get(card.tone, "blue")),
                    *[
                        dmc.Text(line, size="xs", c="dimmed")
                        for line in card.lines
                    ],
                ],
                p="xs",
                withBorder=True,
                radius="sm",
            )
            for card in cards
        ],
        gap=4,
    )


def handle_hints(
    calc_store: dict | None,
    file_props: dict | None,
    sel_order: str | None,
    hist_back: int | None,
    matrix_size: int | None,
    calc_cache: CalcCache,
    store: FileStore,
    marker_store: MarkerStore | None,
) -> object:
    """Build local hints for the current matrix window."""
    placeholder = dmc.Text(
        "Подсказки появятся после пересчёта",
        size="xs",
        c="dimmed",
    )
    if not calc_store or not file_props:
        return placeholder
    core = calc_cache.get(calc_store.get("calc_id"))
    entry = store.get(file_props.get("upload_id"))
    if core is None or entry is None:
        return placeholder
    order = max(0, int(sel_order or 1) - 1)
    order = min(order, entry.orders - 1)
    sorted_flag = bool(file_props.get("sorted", False))
    data = entry.data_for(sorted_flag)
    try:
        cards = hints.build_hints(
            data,
            order,
            int(hist_back or 0),
            int(matrix_size or core.matrix_size),
            entry.nums,
            marker_store=marker_store,
            core=core,
        )
    except Exception as exc:
        return dmc.Text(f"Подсказки: ошибка — {exc}", size="xs", c="red")
    return _hint_components(cards)


def sync_chance_methods(
    cells: dict | Sequence[Sequence[int]] | None,
    methods: Sequence[str] | None,
    order: int = 1,
) -> tuple[list[dict], object]:
    """Enable Homo's only while cells are picked and drop it when they are gone."""
    has_cells = bool(_cells_for_order(cells, order))
    data = ld.chancesMethodsData(has_cells)
    current = list(methods or (ld.CHANCE_METHOD_TEST,))
    if not has_cells and ld.CHANCE_METHOD_HOMO in current:
        rest = [item for item in current if item != ld.CHANCE_METHOD_HOMO]
        return data, rest or [ld.CHANCE_METHOD_TEST]
    return data, no_update


def handle_prognosis(
    file_props: dict | None,
    matrix_size: int | None,
    sorted_flag: bool | None,
    hist_back: int | None,
    matrix_hist: int | None,
    store: FileStore,
    cache: PrognosisCache | None = None,
    marker_store: MarkerStore | None = None,
) -> object:
    """Build the winner-gap chart for the current package of matrices.

    The visible window starts at ``hist_back`` and spans ``matrix_hist``
    matrices, so the chart never renders the whole archive.  The series is
    stored in the marker database per archive hash, matrix size and sorted
    flag, and is reused on later runs instead of being recomputed.
    """
    if not file_props:
        return no_update
    entry = store.get(file_props.get("upload_id"))
    if entry is None:
        return no_update

    rows = entry.data.shape[0]
    m_size = max(2, min(int(matrix_size or config.STARTUP_MATRIX_SIZE), rows - 1))
    hist_from = max(1, int(hist_back or 1))
    span = max(1, int(matrix_hist or config.STARTUP_MATRIX_HIST))
    hist_to = min(hist_from + span - 1, rows - m_size - 1)
    if hist_to < hist_from:
        return no_update

    key = (file_props.get("upload_id"), m_size, bool(sorted_flag), hist_from, hist_to)
    series = cache.get(key) if cache is not None else None
    if series is None:
        series = _prognosis_window(
            entry,
            m_size,
            bool(sorted_flag),
            hist_from,
            hist_to,
            marker_store,
        )
        if cache is not None:
            cache.put(key, series)
    return lg.drawPrognosisChart(series, hist_from, entry.orders, hist_from, hist_to)


def _prognosis_window(
    entry: FileEntry,
    matrix_size: int,
    sorted_flag: bool,
    hist_from: int,
    hist_to: int,
    marker_store: MarkerStore | None,
) -> pd.DataFrame:
    """Load the stored window, or compute the series once and persist it."""
    archive = entry.filename
    digest = archive_digest(entry.data)
    if marker_store is not None:
        stored = marker_store.load_prognosis(
            archive=archive,
            archive_hash=digest,
            matrix_size=matrix_size,
            sorted_flag=sorted_flag,
            hist_from=hist_from,
            hist_to=hist_to,
        )
        expected = (hist_to - hist_from + 1) * int(entry.orders or 1)
        if len(stored) >= expected:
            return stored

    series = pipeline.compute_prognosis_series(
        entry.data, matrix_size, sorted_flag=sorted_flag
    )
    if marker_store is not None and not series.empty:
        marker_store.save_prognosis(
            archive=archive,
            archive_hash=digest,
            matrix_size=matrix_size,
            sorted_flag=sorted_flag,
            series=series,
        )
    window = series[
        (series["hist_back"] >= hist_from) & (series["hist_back"] <= hist_to)
    ]
    return window.reset_index(drop=True)


def handle_upload(
    contents: str | None,
    filename: str | None,
    sorted_flag: bool | None,
    file_props: dict | None,
    store: FileStore,
    calc_cache: CalcCache,
    marker_store: MarkerStore | None = None,
    methods: Sequence[str] | None = None,
    all_orders: bool = False,
    chances_cache: ChancesCache | None = None,
) -> tuple:
    """Parse an uploaded CSV, store it server-side and rebuild all figures."""
    if not contents or not filename:
        return NO_UPDATE_15

    try:
        csv_arr, matrix_max, max_order = ld.readFileContent(contents, bool(sorted_flag))
        h_back = config.STARTUP_HIST_BACK
        matrix_size = min(config.STARTUP_MATRIX_SIZE, matrix_max - h_back)
        if matrix_size < 2:
            raise ValueError("В файле слишком мало строк для матрицы")

        max_nums = int(csv_arr.max())
        if max_nums < 1:
            raise ValueError("В файле нет положительных номеров треков")

        order = 0
        deep_mode = int((file_props or {}).get("deep_mode", 0))
        deep = max(0, int((file_props or {}).get("deep", 0)))

        upload_id = store.put(
            FileEntry(filename=filename, data=csv_arr, nums=max_nums, orders=max_order)
        )
        entry = store.get(upload_id)
        data = entry.data_for(bool(sorted_flag))
        track_num = ld.autoSelectNextTrack(data, h_back, order)
        track_num = max(0, min(track_num, max_nums - 1))
        order_data = data[h_back: h_back + matrix_size, order]
        win_ctx = window_context(data, h_back, order, max_order, order_data)
        win_track = win_ctx.win_track
        other_win_tracks = win_ctx.other_win_tracks
        core = pipeline.compute_core(
            order_data,
            matrix_size,
            max_nums,
            track_num,
            deep_mode,
            marker_resolver=marker_store.resolve if marker_store else None,
        )
        deep = min(deep, len(core.levels_fft) - 1)
        repeated_track = win_ctx.repeated_track
        if marker_store is not None:
            marker_store.save_core(
                core,
                archive=filename,
                archive_hash=archive_digest(csv_arr),
                order_index=order,
                hist_back=h_back,
                win_track=win_track,
                sorted_flag=bool(sorted_flag),
                deep_mode=deep_mode,
                orders=max_order,
                repeated_track=repeated_track,
            )
        key = (
            upload_id,
            order,
            h_back,
            matrix_size,
            deep_mode,
            False,
            bool(sorted_flag),
        )
        calc_id = calc_cache.put(core, key=key)
        chances = _chances_values(
            core,
            methods,
            {},
            bool(all_orders),
            entry,
            upload_id,
            order,
            h_back,
            matrix_size,
            bool(sorted_flag),
            chances_cache,
        )
        fig_matrix, fig_chances = pipeline.build_figures(
            core,
            [0.5, 0.5],
            deep,
            deep_mode,
            win_track,
            other_win_tracks,
            _view_revision({"upload_id": upload_id}, order, h_back, matrix_size, sorted_flag),
            chances=chances,
        )

        props = {
            "upload_id": upload_id,
            "filename": filename,
            "nums": max_nums,
            "orders": max_order,
            "deep_mode": deep_mode,
            "deep": deep,
            "sorted": bool(sorted_flag),
        }
        orders_list = [
            {"label": f"Order {i + 1}", "value": str(i + 1)} for i in range(max_order)
        ]
        error_text, error_style = _ok()
        return outputs(
            UPLOAD_OUTPUTS,
            matrix=fig_matrix,
            chances=fig_chances,
            calc_store={"calc_id": calc_id, "track_num": track_num},
            file_props=props,
            order_data=orders_list,
            order_value="1",
            track_data=ld.setTrackList(track_num, max_nums, h_back, win_track),
            track_value=str(track_num + 1),
            info_card=fileInfoCard(
                filename, matrix_max, max_order, max_nums, core.calc_time
            ),
            matrix_max=matrix_max - h_back,
            matrix_value=matrix_size,
            mr_table=mrTableData(core.mr_table, win_track, core.track_max_deep),
            error_text=error_text,
            error_style=error_style,
            cells={},
        )
    except Exception as exc:
        error_text, error_style = _error(f"Не удалось загрузить файл: {exc}")
        return outputs(UPLOAD_OUTPUTS, error_text=error_text, error_style=error_style)


VIEW_TRIGGERS = ("id-track-select", "id-slider-balance", "id-markov-deep")


def _thinned_tracks(
    chances: Sequence[float],
    gate: float | None,
    off_tracks: Sequence[int] | None,
    max_nums: int,
) -> list[int]:
    """Tracks dropped from the matrix: the picked ones plus those below the gate.

    The gate is compared with the same percentages the chances figure shows, so
    the level drawn on the plot and the thinning agree.
    """
    off = {
        int(track)
        for track in (off_tracks or ())
        if 1 <= int(track) <= max_nums
    }
    if gate is not None:
        percents = lc.chancesToPercentes(list(chances))
        for track, value in enumerate(percents, start=1):
            if float(value) < float(gate):
                off.add(track)
    return sorted(off)


def handle_recalc(
    triggered_id: str | None,
    _n_clicks: int | None,
    sel_order: str | None,
    hist_back: int | None,
    m_size: int | None,
    slider_val: float | None,
    sel_track: str | None,
    sorted_flag: bool | None,
    calc_f: bool | None,
    deep: int | None,
    file_props: dict | None,
    store: FileStore,
    calc_cache: CalcCache,
    marker_store: MarkerStore | None = None,
    selected_cells: Sequence[Sequence[int]] | None = None,
    methods: Sequence[str] | None = None,
    all_orders: bool = False,
    chances_cache: ChancesCache | None = None,
    gate: float | None = None,
    off_tracks: Sequence[int] | None = None,
) -> tuple:
    """Recalculate figures when any matrix parameter changes.

    Window changes rebuild both figures.  Track, balance and depth changes only
    patch the affected traces/axes, so the heatmaps are not re-sent.  Picked
    cells are kept per order: switching the order loads that order's marks,
    while a moved history window clears them and a shrunken matrix prunes them.
    Tracks picked on the chances figure and tracks below its gate are dropped
    from the recomputed matrix.  ``id-but-reset-off`` clears both the gate and
    the picked tracks, so the matrix comes back whole.
    """
    if not triggered_id or not file_props:
        return NO_UPDATE_10

    reset_off = triggered_id == "id-but-reset-off"
    if reset_off:
        gate = None
        off_tracks = ()

    entry = store.get(file_props.get("upload_id"))
    if entry is None:
        error_text, error_style = _error("Файл не найден, загрузите CSV заново")
        return outputs(
            RECALC_OUTPUTS, error_text=error_text, error_style=error_style
        )

    try:
        rows = entry.data.shape[0]
        h_back = max(0, int(hist_back or 0))
        h_back = min(h_back, max(0, rows - 2))
        m_size = max(2, min(int(m_size or 0), rows - h_back))

        order = int(sel_order or 1) - 1
        if not 0 <= order < entry.orders:
            raise ValueError("Некорректный номер порядка")

        track_num = int(sel_track or 1) - 1
        track_num = max(0, min(track_num, entry.nums - 1))
        deep = max(0, int(deep or 0))
        deep_mode = int(file_props.get("deep_mode", 0))
        balance = min(1.0, max(0.1, float(slider_val or 0.5)))

        data = entry.data_for(bool(sorted_flag))
        order_data = data[h_back: h_back + m_size, order]

        key = (
            file_props.get("upload_id"),
            order,
            h_back,
            m_size,
            deep_mode,
            bool(calc_f),
            bool(sorted_flag),
        )
        core = calc_cache.find(key)
        if core is None:
            core = pipeline.compute_core(
                order_data,
                m_size,
                entry.nums,
                track_num,
                deep_mode,
                bool(calc_f),
                marker_resolver=marker_store.resolve if marker_store else None,
            )
        off = _thinned_tracks(
            _chances_values(
                core,
                methods,
                _prune_cell_store(selected_cells, m_size, len(core.levels_fft)),
                bool(all_orders),
                entry,
                file_props.get("upload_id"),
                order,
                h_back,
                m_size,
                bool(sorted_flag),
                chances_cache,
                off_tracks=off_tracks,
            ),
            gate,
            off_tracks,
            core.max_nums,
        )
        if off:
            key = key + (tuple(off),)
            thinned = calc_cache.find(key)
            if thinned is None:
                thinned = pipeline.compute_core(
                    order_data,
                    m_size,
                    entry.nums,
                    track_num,
                    deep_mode,
                    bool(calc_f),
                    marker_resolver=marker_store.resolve if marker_store else None,
                    off_tracks=off,
                )
            core = thinned
        core = replace(core, track_num=track_num)
        deep = min(deep, len(core.levels_fft) - 1)
        calc_id = calc_cache.put(core, key=key)
        cells_store = _prune_cell_store(
            selected_cells, m_size, len(core.levels_fft)
        )
        if triggered_id in CELL_RESET_TRIGGERS:
            cells_store = {}
        cells = _cells_for_order(cells_store, order + 1)

        if triggered_id in VIEW_TRIGGERS:
            if triggered_id == "id-track-select":
                return outputs(
                    RECALC_OUTPUTS,
                    matrix=_track_patch(core, deep, track_num, balance, cells),
                    calc_store={"calc_id": calc_id, "track_num": track_num},
                    cells=cells_store,
                )
            if triggered_id == "id-slider-balance":
                return outputs(
                    RECALC_OUTPUTS,
                    matrix=_layout_patch(balance),
                    cells=cells_store,
                )
            if deep == int(file_props.get("deep", 0)):
                return NO_UPDATE_10
            return outputs(
                RECALC_OUTPUTS,
                matrix=_deep_patch(core, deep, track_num, balance, cells),
                file_props={
                    **file_props,
                    "deep": deep,
                    "sorted": bool(sorted_flag),
                },
                cells=cells_store,
            )

        win_ctx = window_context(data, h_back, order, entry.orders, order_data)
        win_track = win_ctx.win_track
        other_win_tracks = win_ctx.other_win_tracks
        repeated_track = win_ctx.repeated_track
        if marker_store is not None:
            marker_store.save_core(
                core,
                archive=entry.filename,
                archive_hash=archive_digest(entry.data),
                order_index=order,
                hist_back=h_back,
                win_track=win_track,
                sorted_flag=bool(sorted_flag),
                deep_mode=deep_mode,
                orders=entry.orders,
                repeated_track=repeated_track,
            )

        fig_matrix, fig_chances = pipeline.build_figures(
            core,
            [1.0 - balance, balance],
            deep,
            deep_mode,
            win_track,
            other_win_tracks,
            _view_revision(file_props, order, h_back, m_size, sorted_flag),
            cells,
            _chances_values(
                core,
                methods,
                cells_store,
                bool(all_orders),
                entry,
                file_props.get("upload_id"),
                order,
                h_back,
                m_size,
                bool(sorted_flag),
                chances_cache,
                off_tracks=off_tracks,
            ),
        )

        error_text, error_style = _ok()
        return outputs(
            RECALC_OUTPUTS,
            matrix=fig_matrix,
            chances=fig_chances,
            calc_store={"calc_id": calc_id, "track_num": track_num},
            info_card=fileInfoCard(
                entry.filename, rows, entry.orders, entry.nums, core.calc_time
            ),
            mr_table=mrTableData(core.mr_table, win_track, core.track_max_deep),
            track_data=ld.setTrackList(track_num, entry.nums, h_back, win_track, off),
            error_text=error_text,
            error_style=error_style,
            file_props={
                **file_props,
                "deep": deep,
                "sorted": bool(sorted_flag),
            },
            cells=cells_store,
            gate_state=(
                {"gate": None, "dim": False, "off": []} if reset_off else no_update
            ),
        )
    except Exception as exc:
        error_text, error_style = _error(f"Ошибка пересчёта: {exc}")
        return outputs(RECALC_OUTPUTS, error_text=error_text, error_style=error_style)


def handle_click(
    click_data: dict | None,
    slider_val: float | None,
    calc_store: dict | None,
    calc_cache: CalcCache,
    file_props: dict | None,
    selected_cells: dict | Sequence[Sequence[int]] | None = None,
    order: int | None = None,
) -> tuple:
    """Handle a click on the matrix figure.

    A plain click selects the depth level, a Ctrl+click toggles a white mark on
    the matrix cell under the cursor.  Returns the patch, the new depth, the
    updated file properties and the picked cells.
    """
    if not click_data or "points" not in click_data or not calc_store or not file_props:
        return outputs(CLICK_OUTPUTS)

    point = click_data["points"][0]
    core = calc_cache.get(calc_store.get("calc_id"))
    if core is None:
        return outputs(CLICK_OUTPUTS)

    index_map = lg.trace_index_map(core.calc_f)
    matrix_indexes = {index_map[uid] for uid in lg.matrix_trace_uids(core.calc_f)}
    if int(point.get("curveNumber", -1)) not in matrix_indexes:
        return outputs(CLICK_OUTPUTS)

    balance = min(1.0, max(0.1, float(slider_val or 0.5)))
    track_num = int(calc_store.get("track_num", core.track_num))
    track_num = max(0, min(track_num, len(core.tracks_points) - 1))
    core = replace(core, track_num=track_num)
    deep = max(0, min(int(file_props.get("deep", 0)), len(core.levels_fft) - 1))
    order_num = max(1, int(order or 1))
    cells_store = _prune_cell_store(
        selected_cells, core.matrix_size, len(core.levels_fft)
    )
    cells = _cells_for_order(cells_store, order_num)

    if click_data.get("ctrl"):
        try:
            cell = [int(round(float(point["x"]))), int(round(float(point["y"])))]
        except (KeyError, TypeError, ValueError):
            return outputs(CLICK_OUTPUTS)
        if not (
            0 <= cell[0] < core.matrix_size
            and 0 <= cell[1] < len(core.levels_fft)
        ):
            return outputs(CLICK_OUTPUTS)
        cells = (
            [item for item in cells if item != cell]
            if cell in cells
            else cells + [cell]
        )
        return outputs(
            CLICK_OUTPUTS,
            matrix=_cell_patch(core, deep, track_num, balance, cells),
            cells=_cells_store(cells_store, order_num, cells),
        )

    deep = int(point.get("y", 0))
    if not 0 <= deep < len(core.levels_fft):
        return outputs(CLICK_OUTPUTS)

    return outputs(
        CLICK_OUTPUTS,
        matrix=_deep_patch(core, deep, track_num, balance, cells),
        deep=deep,
        file_props={**file_props, "deep": deep},
    )


def handle_diff_mode(
    _mode0: int | None,
    _mode1: int | None,
    _mode2: int | None,
    file_props: dict | None,
    triggered_id: str | None,
) -> tuple:
    """Switch deep-shift analysis mode (Stazis / Deep Y / Smart)."""
    if not file_props:
        return no_update, no_update

    mapping = {"id-mode-stazis": 0, "id-mode-deep": 1, "id-mode-smart": 2}
    deep_mode = mapping.get(triggered_id, int(file_props.get("deep_mode", 0)))
    props = {**file_props, "deep_mode": deep_mode}
    return props, mode_icon(deep_mode)


def handle_toggle_drawer(n_clicks: int | None, is_open: bool | None) -> bool:
    """Toggle the foot drawer open/closed."""
    if not n_clicks:
        return False
    return not bool(is_open)


def handle_toggle_section(
    n_clicks: int | None,
    is_open: bool | None,
    triggered_id: str | None = None,
) -> bool:
    """Toggle one collapsible workspace section, keeping its state on no click."""
    if not n_clicks:
        return bool(is_open)
    return not bool(is_open)


def handle_3d(
    n_clicks: int | None,
    calc_store: dict | None,
    calc_cache: CalcCache,
) -> tuple:
    """Open the 3D surface in a browser modal."""
    if not n_clicks or not calc_store:
        return no_update, no_update

    core = calc_cache.get(calc_store.get("calc_id"))
    if core is None:
        return no_update, no_update

    return True, lg.draw3D(np.array(core.diff_waves))


def handle_close_3d(_n_clicks: int | None) -> bool:
    return False


def _forward_summary(marker_store: MarkerStore) -> pd.DataFrame:
    """Hit-rate and leader gap per order, read forward from the stored matrices."""
    try:
        import forward as fw
        import libdatas as ld

        matrices = marker_store.matrices_frame()
        matrices = matrices[matrices["matrix_size"] == config.PACK_MATRIX_SIZE]
        if matrices.empty:
            return pd.DataFrame()
        data = ld._load_csv_as_array(str(config.DEFAULT_CSV))
        table = fw.forward_table(matrices=matrices, data=data, top_k=config.HOMO_TOP_K)
        return fw.summarize(table)
    except Exception:
        return pd.DataFrame()


def _dynamics_summary(marker_store: MarkerStore) -> pd.DataFrame:
    """Point metrics for every dense multi-scale run (no null in the UI)."""
    columns = [
        "run",
        "order",
        "W",
        "states",
        "targets",
        "cov1",
        "cov2",
        "cov3",
        "base",
        "pers2",
        "zone_share",
        "zone_cov2",
        "spearman2",
    ]
    try:
        runs = marker_store.runs_table(1000)
        runs = runs[runs["window_policy"] == "dense"]
        rows = []
        for run in runs.to_dict("records"):
            result = analyze_dynamics.report_run(marker_store, run, top_k=5)
            if result is not None:
                rows.append(result)
        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(rows)[columns]
    except Exception:
        return pd.DataFrame(columns=columns)


def _dynamics_chart(
    marker_store: MarkerStore,
    order_value: str | None,
) -> object | None:
    """Forecast-favourability curves for the latest W=240 dense package."""
    try:
        runs = marker_store.runs_table(1000)
        runs = runs[
            (runs["window_policy"] == "dense")
            & (runs["matrix_size"] == config.PACK_MATRIX_SIZE)
        ]
        if runs.empty:
            return None
        runs = runs.sort_values("id", ascending=False).drop_duplicates(
            "order_num", keep="first"
        )
        if order_value not in (None, "all"):
            runs = runs[runs["order_num"] == int(order_value)]
        if runs.empty:
            return None
        frames = []
        for run in runs.to_dict("records"):
            frame = analyze_dynamics.dynamics_curve(marker_store, run)
            if frame.empty:
                continue
            frame["order"] = int(run["order_num"])
            frames.append(frame)
        if not frames:
            return None
        combined = pd.concat(frames, ignore_index=True)
        numeric = [
            column
            for column in combined.select_dtypes(include="number").columns
            if column != "order"
        ]
        data = combined.groupby("hist_back", as_index=False)[numeric].mean()
        order_count = int(combined["order"].nunique())
        order_label = (
            f"order {int(order_value)}"
            if order_value not in (None, "all")
            else f"{order_count} ордера"
        )
        return lg.drawDynamicsChart(
            data,
            title=f"Благоприятность прогноза · W=240 · {order_label}",
        )
    except Exception:
        return None


def handle_history(
    marker_store: MarkerStore | None,
    order_value: str | None,
    min_matrices: int | None,
    bucket: int = 100,
    cache: HistoryCache | None = None,
) -> list:
    """Build the aggregated history tab from the marker database.

    Results are cached per filter combination until the database changes.
    """
    if marker_store is None:
        return [dmc.Alert("Хранилище маркеров недоступно", color="red")]

    threshold = max(1, int(min_matrices or 1))
    key = (str(order_value), threshold, int(bucket), marker_store.revision)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached

    df = am.load_occurrences(marker_store)
    runs = marker_store.run_stats()
    summary = {
        "matrices": marker_store.count_matrices(),
        "markers": marker_store.count_markers(),
        "occurrences": len(df),
        "winners": int(df.loc[df["is_winner"] == 1, "matrix_id"].nunique())
        if not df.empty
        else 0,
        "runs": runs["runs"],
        "total_sec": runs["total_sec"],
        "last_sec": (runs["last"] or {}).get("duration_sec", 0.0),
    }

    if order_value not in (None, "all"):
        df = df[df["order_index"] == int(order_value) - 1]

    table = am.marker_table(df, threshold) if not df.empty else pd.DataFrame()
    top = table.head(15)
    fig_fav = lg.drawFavChart(top)

    if top.empty:
        fig_depth = lg.drawDepthChart(pd.DataFrame())
        deep_df = pd.DataFrame()
    else:
        best = top.iloc[0]
        depth = am.depth_table(df, int(best["marker_id"]), bucket=bucket)
        fig_depth = lg.drawDepthChart(depth, str(best["marker"]))
        deep_df = am.deep_table(df, int(best["marker_id"]), min_matrices=3)

    columns = [
        "marker",
        "matrices",
        "winner_hits",
        "winner_share",
        "expected_share",
        "excess",
    ]
    display = table.head(40)[columns] if not table.empty else pd.DataFrame(columns=columns)
    freq_df = am.freq_table(df, 1) if not df.empty else pd.DataFrame()
    combo_df = am.freq_combo_table(df) if not df.empty else pd.DataFrame()
    clusters_df = marker_store.clusters_table(200)
    if not clusters_df.empty and order_value not in (None, "all"):
        clusters_df = clusters_df[clusters_df["order_num"] == int(order_value)]
    forward_df = _forward_summary(marker_store)
    dynamics_df = _dynamics_summary(marker_store)
    if not dynamics_df.empty and order_value not in (None, "all"):
        dynamics_df = dynamics_df[dynamics_df["order"] == int(order_value)]
    fig_dynamics = _dynamics_chart(marker_store, order_value)
    children = historyContent(
        summary,
        display,
        fig_fav,
        fig_depth,
        freq_df=freq_df,
        combo_df=combo_df,
        deep_df=deep_df,
        clusters_df=clusters_df,
        forward_df=forward_df,
        dynamics_df=dynamics_df,
        fig_dynamics=fig_dynamics,
        runs_df=marker_store.runs_table(20),
    )
    if cache is not None:
        cache.put(key, children)
    return children


def handle_collect(
    n_clicks: int | None,
    matrix_hist: int | None,
    m_size: int | None,
    sel_order: str | None,
    file_props: dict | None,
    store: FileStore,
    marker_store: MarkerStore | None,
    min_matrices: int | None = None,
    cache: HistoryCache | None = None,
) -> tuple:
    """Collect ``matrix_hist`` matrices into the history database."""
    if not n_clicks or not file_props or marker_store is None:
        return no_update, no_update, no_update

    entry = store.get(file_props.get("upload_id"))
    if entry is None:
        error_text, error_style = _error("Файл не найден, загрузите CSV заново")
        return no_update, error_text, error_style

    try:
        order_index = int(sel_order or 1) - 1
        count = max(1, int(matrix_hist or 1))
        collect_markers.collect_array_with_run(
            entry.data,
            entry.filename,
            order_index,
            count,
            1,
            max(2, int(m_size or config.STARTUP_MATRIX_SIZE)),
            marker_store,
            sorted_flag=bool(file_props.get("sorted", False)),
            deep_mode=int(file_props.get("deep_mode", 0)),
            orders=entry.orders,
        )
        if cache is not None:
            cache.clear()
        children = handle_history(marker_store, "all", min_matrices, cache=cache)
        error_text, error_style = _ok()
        return children, error_text, error_style
    except Exception as exc:
        error_text, error_style = _error(f"Ошибка сбора истории: {exc}")
        return no_update, error_text, error_style


def handle_clear_db(
    confirm_clicks: int | None,
    cancel_clicks: int | None,
    triggered_id: str | None,
    marker_store: MarkerStore | None,
    min_matrices: int | None = None,
    cache: HistoryCache | None = None,
) -> tuple:
    """Clear the marker database after confirmation."""
    if triggered_id == "id-but-clear-confirm" and confirm_clicks:
        if marker_store is not None:
            marker_store.clear_all()
            if cache is not None:
                cache.clear()
            return False, handle_history(
                marker_store, "all", min_matrices, cache=cache
            )
        return False, no_update
    return False, no_update
