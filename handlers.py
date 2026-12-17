from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import dash_mantine_components as dmc
import numpy as np
import plotly.graph_objects as go
from dash import Patch, dcc, no_update

import config
import hints
import libcore as lc
import libdatas as ld
import libgraphs as lg
import observer
import pipeline
import research_ui as ru
import trajectory as tj
import wave_lab as wl
from layout import (
    GRAPH_CONFIG,
    archiveTable,
    dataTable,
    fileInfoCard,
    mode_icon,
    placeholder,
)
from state import CalcCache, FileEntry, FileStore

UPLOAD_OUTPUTS = (
    "matrix",
    "calc_store",
    "file_props",
    "order_data",
    "order_value",
    "track_data",
    "track_value",
    "info_card",
    "matrix_max",
    "matrix_value",
    "error_text",
    "error_style",
    "cells",
)

RECALC_OUTPUTS = (
    "matrix",
    "calc_store",
    "info_card",
    "track_data",
    "error_text",
    "error_style",
    "file_props",
    "cells",
)

CLICK_OUTPUTS = ("matrix", "deep", "file_props", "cells")

NO_UPDATE_13 = (no_update,) * len(UPLOAD_OUTPUTS)
NO_UPDATE_8 = (no_update,) * len(RECALC_OUTPUTS)

TRAJECTORY_OUTPUTS = ("path", "joint", "comp", "peaks", "scenarios", "decision", "archive")
HISTORY_OUTPUTS = ("content", "frames", "frame_value")
WAVE_OUTPUTS = ("sums", "phase", "disable", "card")

CELL_RESET_TRIGGERS = ("id-hist-back",)


def outputs(spec: Sequence[str], **values) -> tuple:
    """Build a multi-output tuple by name; unset names stay ``no_update``."""
    unknown = set(values) - set(spec)
    if unknown:
        raise KeyError(f"unknown outputs: {sorted(unknown)}")
    return tuple(values.get(name, no_update) for name in spec)


@dataclass(frozen=True, slots=True)
class WindowContext:
    """Winner tracks of one matrix window, shared by upload and recalc."""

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
    """Stable Plotly ``uirevision`` key for one matrix window."""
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
    """Drop picked cells that fall outside the current matrix window."""
    result: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for cell in cells or ():
        try:
            x, deep = int(cell[0]), int(cell[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (0 <= x < matrix_size and 0 <= deep < deep_count):
            continue
        key = (x, deep)
        if key in seen:
            continue
        seen.add(key)
        result.append([x, deep])
    return result


def _cells_for_order(
    cell_store: dict | Sequence[Sequence[int]] | None,
    order: int,
) -> list[list[int]]:
    """Picked cells of one order (1-based) from the per-order cell store."""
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
    )
    patch["layout"]["shapes"] = shapes
    patch["layout"]["annotations"] = annotations
    return patch


@dataclass(frozen=True, slots=True)
class ViewContext:
    """Одна карточка кадра и причина, по которой её нет."""

    conn: sqlite3.Connection | None
    run: ru.RunRef | None
    card: dict | None
    t: int
    note: str | None
    archive: tj.Archive | None


_ARCHIVE_CACHE: dict[tuple[str, int, int], tj.Archive] = {}
_ARCHIVE_CACHE_MAX = 4


def _archive(run: ru.RunRef | None) -> tj.Archive | None:
    """Archive of a run, parsed once per file version.

    ``load_archive`` reads and hashes the whole CSV (~77 ms on 7001 rows) and
    the trajectories tab asks for it twice per callback, so the parsed archive
    is cached by path, mtime and size.
    """
    if run is None:
        return None
    path = Path(run.path)
    if not path.is_absolute():
        path = config.BASE_DIR / path
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    archive = _ARCHIVE_CACHE.get(key)
    if archive is None:
        try:
            archive = tj.load_archive(path)
        except (OSError, ValueError):
            return None
        _ARCHIVE_CACHE[key] = archive
        while len(_ARCHIVE_CACHE) > _ARCHIVE_CACHE_MAX:
            _ARCHIVE_CACHE.pop(next(iter(_ARCHIVE_CACHE)))
    return archive if archive.checksum == run.checksum else None


def resolve_view(
    order: int,
    window: int,
    hist_back: int,
    sorted_flag: bool,
    file_props: dict | None,
) -> ViewContext:
    """Карточка на ``t = N - hist_back`` или причина её отсутствия."""
    conn = ru.connect()
    checksum = (file_props or {}).get("checksum")
    run = ru.pick_run(
        conn, order, window, checksum=checksum, sorted_flag=bool(sorted_flag)
    )
    archive = _archive(run)
    rows = archive.size if archive is not None else (run.rows if run is not None else 0)
    t = max(1, int(rows) - int(hist_back))
    note = ru.mismatch(
        run,
        None if archive is None else archive.checksum,
        bool(sorted_flag),
        order,
        window,
    )
    if note is None and run is not None and archive is None:
        note = f"Архив запуска {run.id} недоступен или изменился"
    card = None
    if note is None and run is not None:
        if t < int(run.window):
            note = f"H-back {int(hist_back)} меньше окна W{int(window)}: кадр не определён"
        else:
            try:
                card = ru.card(conn, run.id, t)
            except (KeyError, sqlite3.Error) as exc:
                note = f"Кадр H-back {int(hist_back)} недоступен: {exc.args[0] if exc.args else exc}"
    return ViewContext(conn, run, card, t, note, archive)


def _close(context: ViewContext) -> None:
    if context.conn is not None:
        context.conn.close()


def _note(text: str) -> dmc.Alert:
    return dmc.Alert(text, color="yellow", variant="light", title="Источник")


def _hint_components(cards: Sequence[hints.HintCard]) -> object:
    if not cards:
        return placeholder("Подсказок нет для этого кадра")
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
                    *[dmc.Text(line, size="xs", c="dimmed") for line in card.lines],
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
    window: int | None,
    hist_back: int | None,
    sel_track: str | None,
    sorted_flag: bool | None,
) -> object:
    """Подсказки по карточке кадра."""
    if not calc_store or not file_props:
        return placeholder("Подсказки появятся после пересчёта")
    context = resolve_view(
        int(sel_order or 1), int(window or config.STARTUP_WINDOW),
        int(hist_back or 0), bool(sorted_flag), file_props,
    )
    try:
        if context.card is None:
            return _note(context.note or "Карточка недоступна")
        return _hint_components(
            hints.build_hints(
                context.card, int(sel_track or 1), int(hist_back or 0)
            )
        )
    finally:
        _close(context)


def handle_track_options(
    file_props: dict | None,
    hist_back: int | None,
    sel_order: str | None,
    store: FileStore,
) -> object:
    """Track selector options that follow the matrix window."""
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
    return ld.setTrackList(0, entry.nums, int(hist_back or 0), win_ctx.win_track)


def handle_upload(
    contents: str | None,
    filename: str | None,
    sorted_flag: bool | None,
    file_props: dict | None,
    store: FileStore,
    calc_cache: CalcCache,
) -> tuple:
    """Parse an uploaded CSV, store it server-side and rebuild the matrix."""
    if not contents or not filename:
        return NO_UPDATE_13

    try:
        csv_arr, matrix_max, max_order, checksum = ld.readFileContentWithChecksum(
            contents, bool(sorted_flag)
        )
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
        core = pipeline.compute_core(
            order_data,
            matrix_size,
            max_nums,
            track_num,
            deep_mode,
        )
        deep = min(deep, len(core.levels_fft) - 1)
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
        fig_matrix = pipeline.build_figures(
            core,
            [0.5, 0.5],
            deep,
            deep_mode,
            _view_revision({"upload_id": upload_id}, order, h_back, matrix_size, sorted_flag),
        )

        props = {
            "upload_id": upload_id,
            "filename": filename,
            "checksum": checksum,
            "nums": max_nums,
            "orders": max_order,
            "deep_mode": deep_mode,
            "deep": deep,
            "sorted": bool(sorted_flag),
            "group": False,
        }
        orders_list = [
            {"label": f"Order {i + 1}", "value": str(i + 1)} for i in range(max_order)
        ]
        error_text, error_style = _ok()
        return outputs(
            UPLOAD_OUTPUTS,
            matrix=fig_matrix,
            calc_store={"calc_id": calc_id, "track_num": track_num},
            file_props=props,
            order_data=orders_list,
            order_value="1",
            track_data=ld.setTrackList(track_num, max_nums, h_back, win_ctx.win_track),
            track_value=str(track_num + 1),
            info_card=fileInfoCard(
                filename, matrix_max, max_order, max_nums, core.calc_time
            ),
            matrix_max=matrix_max - h_back,
            matrix_value=matrix_size,
            error_text=error_text,
            error_style=error_style,
            cells={},
        )
    except Exception as exc:
        error_text, error_style = _error(f"Не удалось загрузить файл: {exc}")
        return outputs(UPLOAD_OUTPUTS, error_text=error_text, error_style=error_style)


VIEW_TRIGGERS = ("id-track-select", "id-slider-balance", "id-markov-deep")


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
    selected_cells: Sequence[Sequence[int]] | None = None,
    group: bool | None = None,
) -> tuple:
    """Recalculate the matrix when any window parameter changes.

    ``group`` switches the computed core to the whole-row window of every
    order.  The figure stays per-order: the group core is cached for the
    package and analysis paths, so the callback returns no figure update.
    """
    if not triggered_id or not file_props:
        return NO_UPDATE_8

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
        if order != config.ALL_ORDERS and not 0 <= order < entry.orders:
            raise ValueError("Некорректный номер порядка")

        track_num = int(sel_track or 1) - 1
        track_num = max(0, min(track_num, entry.nums - 1))
        deep = max(0, int(deep or 0))
        deep_mode = int(file_props.get("deep_mode", 0))
        balance = min(1.0, max(0.1, float(slider_val or 0.5)))

        data = entry.data_for(bool(sorted_flag))

        if group:
            window = data[h_back: h_back + m_size, :]
            key = (
                file_props.get("upload_id"),
                config.ALL_ORDERS,
                h_back,
                m_size,
                deep_mode,
                bool(calc_f),
                bool(sorted_flag),
            )
            core = calc_cache.find(key)
            if core is None:
                core = pipeline.compute_core(
                    window,
                    m_size,
                    entry.nums,
                    0,
                    deep_mode,
                    bool(calc_f),
                    with_fft=False,
                    with_prognosis=True,
                    with_table=False,
                )
                calc_cache.put(core, key=key)
            win_tracks = ld.winnerTracks(data, h_back, entry.orders)
            error_text, error_style = _ok()
            return outputs(
                RECALC_OUTPUTS,
                info_card=fileInfoCard(
                    entry.filename, rows, entry.orders, entry.nums, core.calc_time
                ),
                track_data=ld.setTrackList(
                    0, entry.nums, h_back, None, win_tracks=win_tracks
                ),
                error_text=error_text,
                error_style=error_style,
                file_props={
                    **file_props,
                    "group": True,
                    "deep": deep,
                    "sorted": bool(sorted_flag),
                },
            )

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
            )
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
                return NO_UPDATE_8
            return outputs(
                RECALC_OUTPUTS,
                matrix=_deep_patch(core, deep, track_num, balance, cells),
                file_props={
                    **file_props,
                    "group": False,
                    "deep": deep,
                    "sorted": bool(sorted_flag),
                },
                cells=cells_store,
            )

        win_ctx = window_context(data, h_back, order, entry.orders, order_data)
        fig_matrix = pipeline.build_figures(
            core,
            [1.0 - balance, balance],
            deep,
            deep_mode,
            _view_revision(file_props, order, h_back, m_size, sorted_flag),
            cells,
        )

        error_text, error_style = _ok()
        return outputs(
            RECALC_OUTPUTS,
            matrix=fig_matrix,
            calc_store={"calc_id": calc_id, "track_num": track_num},
            info_card=fileInfoCard(
                entry.filename, rows, entry.orders, entry.nums, core.calc_time
            ),
            track_data=ld.setTrackList(track_num, entry.nums, h_back, win_ctx.win_track),
            error_text=error_text,
            error_style=error_style,
            file_props={
                **file_props,
                "group": False,
                "deep": deep,
                "sorted": bool(sorted_flag),
            },
            cells=cells_store,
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
    """Handle a click on the matrix figure."""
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


def _empty_figure(title: str) -> object:
    fig = go.Figure(layout_template="plotly_dark")
    fig.update_layout(
        title=dict(text=title, x=0.01, y=0.97),
        height=260,
        margin=dict(t=50, l=10, r=10, b=10),
    )
    return fig


ARCHIVE_COLUMNS = (
    ("row", "№"),
    ("order1", "Order 1"),
    ("order2", "Order 2"),
    ("order3", "Order 3"),
    ("order4", "Order 4"),
    ("next", "Кандидаты"),
)

LEADER_STYLE = {"background": "rgba(255, 212, 59, 0.35)", "fontWeight": 700}
CANDIDATE_STYLE = {"background": "rgba(34, 139, 230, 0.35)"}
SELECTED_STYLE = {"outline": "1px solid #f06595", "outlineOffset": "-1px"}
FRAME_STYLE = {"background": "rgba(255, 255, 255, 0.08)"}
NEXT_STYLE = {"color": "rgba(120, 200, 255, 0.95)", "whiteSpace": "nowrap"}


def archive_cut(
    data: np.ndarray | None,
    order: int,
    t: int,
    m_size: int | None,
    hist_back: int,
    card: dict | None,
    track: int,
    next_map: dict[int, tuple[int, ...]] | None = None,
) -> tuple[list[dict], list[tuple[str, str]], dict[tuple[int, int], dict], dict[int, dict]]:
    """Вырезка архива: строка на шаг, колонка на ордер, подсветка треков.

    Значения берутся из загруженного файла (уже с учётом Sorted), поэтому
    вырезка совпадает с матрицей. Строки — шаги от ``t`` вниз до ``t-M+1``,
    то есть свежий кадр сверху, первая колонка —
    номер строки архива, последняя — кандидаты на следующий результат из
    решения этого шага. Подсветка строится по карточке кадра: лидер — жёлтый
    фон, кандидаты решения — голубой, выбранный трек — контур.
    """
    if data is None or data.size == 0:
        return [], list(ARCHIVE_COLUMNS), {}, {}
    rows_count, orders_count = data.shape
    order = max(1, min(int(order), orders_count))
    start = max(0, int(hist_back))
    stop = min(rows_count, start + max(1, int(m_size or 1)))
    next_map = next_map or {}
    columns = [
        ("row", "№"),
        *((f"order{index}", f"Order {index}") for index in range(1, orders_count + 1)),
        ("next", "Кандидаты"),
    ]
    next_position = len(columns) - 1
    leaders: set[int] = set()
    candidates: set[int] = set()
    if card is not None:
        leaders = {int(item) for item in card["лидер"]["треки"]}
        decision = card["решение"]
        if decision is not None:
            candidates = {int(item) for item in decision["кандидаты"]}
            if decision["трек"] is not None:
                candidates.add(int(decision["трек"]))
    rows: list[dict] = []
    styles: dict[tuple[int, int], dict] = {}
    for position, offset in enumerate(range(start, stop)):
        step = t - position
        rows.append(
            {
                "row": offset,
                **{
                    f"order{index}": int(data[offset, index - 1])
                    for index in range(1, orders_count + 1)
                },
                "next": ", ".join(str(item) for item in next_map.get(step, ())),
            }
        )
        for index in range(1, orders_count + 1):
            value = int(data[offset, index - 1])
            style: dict = {}
            if value in leaders:
                style.update(LEADER_STYLE)
            if value in candidates:
                style.update(CANDIDATE_STYLE)
            if value == int(track):
                style.update(SELECTED_STYLE)
            if style:
                styles[(position, index)] = style
    for index in range(1, orders_count + 1):
        styles[(0, index)] = {
            **FRAME_STYLE,
            **styles.get((0, index), {}),
        }
    col_styles = {0: FRAME_STYLE, next_position: NEXT_STYLE}
    return rows, columns, styles, col_styles


def next_candidates(
    conn: sqlite3.Connection,
    run: ru.RunRef,
    t: int,
    m_size: int,
    hist_back: int,
    data: np.ndarray | None,
) -> dict[int, tuple[int, ...]]:
    """Кандидаты на следующий результат для каждой строки вырезки.

    Для строки шага ``s`` берётся решение кадра ``s`` из журнала, а если его нет —
    решение префикса архива ``1..s`` (тот же расчёт, что и при сборке журнала).

    Решения читаются одним запросом на весь отрезок: раньше на каждый шаг
    вызывался :func:`research_ui.card`, а он делает шесть запросов, то есть
    ~1700 запросов ради одной колонки.  Префиксный расчёт выполняется один раз
    на весь архив, а не по разу на каждый недостающий шаг.
    """
    size = max(1, min(int(m_size), int(t)))
    steps = list(range(int(t) - size + 1, int(t) + 1))
    result: dict[int, tuple[int, ...]] = {}
    rows = conn.execute(
        """
        SELECT d.t, d.candidates FROM decisions AS d
        JOIN frames AS f ON f.run_id = d.run_id AND f.t = d.t
        WHERE d.run_id = ? AND d.t BETWEEN ? AND ?
        ORDER BY d.t
        """,
        (run.id, steps[0], steps[-1]),
    ).fetchall()
    for row in rows:
        result[int(row["t"])] = tuple(int(item) for item in json.loads(row["candidates"]))

    missing = [step for step in steps if step not in result]
    archive = _archive(run)
    if missing and archive is not None and data is not None and data.shape[0] == archive.size:
        analyzed = tj.analyze(archive, run.order, run.window)
        for step in missing:
            try:
                state = tj.state_at(analyzed, step)
            except (KeyError, ValueError, IndexError):
                continue
            decision = state["решение"]
            if decision is not None:
                result[step] = tuple(int(item) for item in decision["кандидаты"])
    return result


def candidate_counts(
    next_map: dict[int, tuple[int, ...]] | None,
    steps: Sequence[int],
) -> dict[int, int]:
    """Сколько раз каждое число попало в кандидаты на указанных шагах."""
    counts: dict[int, int] = {}
    for step in steps:
        for value in (next_map or {}).get(int(step), ()):
            number = int(value)
            counts[number] = counts.get(number, 0) + 1
    return counts


def _archive_cut(
    data: np.ndarray | None,
    order: int,
    t: int,
    m_size: int | None,
    hist_back: int,
    card: dict | None,
    track: int,
    next_map: dict[int, tuple[int, ...]] | None = None,
) -> object:
    rows, columns, cell_styles, col_styles = archive_cut(
        data, order, t, m_size, hist_back, card, track, next_map
    )
    if not rows:
        return placeholder("Вырезка появится после загрузки файла")
    table = archiveTable(rows, columns, cell_styles, col_styles)
    legend = dmc.Group(
        [
            dmc.Badge("лидер", size="xs", color="yellow", variant="light"),
            dmc.Badge("кандидаты", size="xs", color="blue", variant="light"),
            dmc.Badge("выбранный трек", size="xs", color="pink", variant="outline"),
        ],
        gap=4,
    )
    steps = [int(t) - position for position in range(len(rows))]
    counts = candidate_counts(next_map, steps)
    limit = int(data.max()) if data is not None and data.size else max(counts, default=0)
    histogram = (
        dcc.Graph(
            figure=lg.drawCandidateHistogram(counts, limit),
            config=GRAPH_CONFIG,
            style={"height": "170px"},
        )
        if counts
        else placeholder("Кандидатов в вырезке нет")
    )
    if card is None:
        return dmc.Stack(
            [
                table,
                placeholder("Подсветка недоступна: нет карточки кадра"),
                histogram,
            ],
            gap=4,
        )
    return dmc.Stack([table, legend, histogram], gap=4)


def handle_trajectories(
    sel_order: str | None,
    window: int | None,
    hist_back: int | None,
    sel_track: str | None,
    sorted_flag: bool | None,
    file_props: dict | None,
    span: int = 240,
    data: np.ndarray | None = None,
    m_size: int | None = None,
) -> tuple:
    """Графики пути, стыков, конкурентов, пиков, сценарии, решение и вырезка архива."""
    order = int(sel_order or 1)
    win = int(window or config.STARTUP_WINDOW)
    track = int(sel_track or 1)
    context = resolve_view(order, win, int(hist_back or 0), bool(sorted_flag), file_props)
    try:
        if context.card is None or context.run is None:
            note = context.note or "Карточка недоступна"
            return outputs(
                TRAJECTORY_OUTPUTS,
                path=_empty_figure("Путь волны"),
                joint=_empty_figure("Поле и стык"),
                comp=_empty_figure("Конкуренты"),
                peaks=_empty_figure("Пики и ядро"),
                scenarios=_note(note),
                decision=_note(note),
                archive=_archive_cut(
                    data,
                    order,
                    context.t,
                    m_size,
                    int(hist_back or 0),
                    None,
                    track,
                ),
            )
        series = ru.series(
            context.conn,
            context.run.id,
            max(context.t - int(span) + 1, context.run.window),
            context.t,
        )
        card = context.card
        decision = card["решение"]
        decision_rows = (
            []
            if decision is None
            else [
                {
                    "вид": decision["вид"],
                    "трек": "—" if decision["трек"] is None else decision["трек"],
                    "основание": decision["основание"],
                    "кандидаты": ", ".join(str(item) for item in decision["кандидаты"]),
                    "горизонт": decision["горизонт"],
                }
            ]
        )
        return outputs(
            TRAJECTORY_OUTPUTS,
            path=ru.fig_path(series, track),
            joint=ru.fig_joint(series, track),
            comp=ru.fig_competitors(series),
            peaks=ru.fig_peaks(card, int(hist_back or 0)),
            scenarios=(
                dataTable(
                    card["сценарии"],
                    (
                        ("вид", "вид"),
                        ("трек", "трек"),
                        ("с", "с"),
                        ("статус", "статус"),
                        ("доказательства", "доказательства"),
                        ("отмена", "отмена"),
                    ),
                )
                if card["сценарии"]
                else placeholder("Активных сценариев нет")
            ),
            decision=(
                dataTable(
                    decision_rows,
                    (
                        ("вид", "вид"),
                        ("трек", "трек"),
                        ("основание", "основание"),
                        ("кандидаты", "кандидаты"),
                        ("горизонт", "горизонт"),
                    ),
                )
                if decision_rows
                else placeholder("Решение на кадре не записано")
            ),
            archive=_archive_cut(
                data,
                order,
                context.t,
                m_size,
                int(hist_back or 0),
                card,
                track,
                next_candidates(
                    context.conn,
                    context.run,
                    context.t,
                    int(m_size or 1),
                    int(hist_back or 0),
                    data,
                ),
            ),
        )
    finally:
        _close(context)


def _history_summary(conn: sqlite3.Connection, run_id: int) -> tuple[list[dict], list[dict]]:
    decisions = [
        dict(row)
        for row in conn.execute(
            """
            SELECT kind, reason, COUNT(*) AS total FROM decisions
            WHERE run_id = ? GROUP BY kind, reason ORDER BY kind, reason
            """,
            (run_id,),
        ).fetchall()
    ]
    hits = [
        dict(row)
        for row in conn.execute(
            """
            SELECT o.horizon,
                   COUNT(*) AS total,
                   SUM(CASE WHEN o.event_ok = 1 THEN 1 ELSE 0 END) AS event_hits,
                   SUM(CASE WHEN o.process_ok = 1 THEN 1 ELSE 0 END) AS process_hits
            FROM outcomes AS o JOIN decisions AS d ON d.id = o.decision_id
            WHERE d.run_id = ? GROUP BY o.horizon ORDER BY o.horizon
            """,
            (run_id,),
        ).fetchall()
    ]
    return decisions, hits


def _facts(conn: sqlite3.Connection, run_id: int, t: int, size: int) -> list[dict]:
    last = conn.execute(
        "SELECT MAX(t) AS last FROM frames WHERE run_id = ?", (run_id,)
    ).fetchone()["last"]
    rows = conn.execute(
        """
        SELECT o.horizon, o.track, o.available_at, o.process_ok, o.event_ok
        FROM outcomes AS o JOIN decisions AS d ON d.id = o.decision_id
        WHERE d.run_id = ? AND d.t = ? ORDER BY o.horizon
        """,
        (run_id, int(t)),
    ).fetchall()
    return [
        {
            "горизонт": row["horizon"],
            "H-back": int(size) - (int(t) + int(row["horizon"])),
            "трек": "—" if row["track"] is None else row["track"],
            "созрел": "да" if last is not None and row["available_at"] <= last else "нет",
            "процесс": "—"
            if row["process_ok"] is None
            else ("да" if row["process_ok"] else "нет"),
            "событие": "—"
            if row["event_ok"] is None
            else ("да" if row["event_ok"] else "нет"),
        }
        for row in rows
    ]


def handle_history(
    sel_order: str | None,
    window: int | None,
    hist_back: int | None,
    sorted_flag: bool | None,
    file_props: dict | None,
    frame_value: str | None,
    facts: dict | None,
    triggered: str | None = None,
) -> tuple:
    """История: решения запуска, сравнение процесса и события, факты h1..3."""
    order = int(sel_order or 1)
    win = int(window or config.STARTUP_WINDOW)
    context = resolve_view(order, win, int(hist_back or 0), bool(sorted_flag), file_props)
    try:
        if context.card is None or context.run is None:
            note = context.note or "Карточка недоступна"
            return outputs(HISTORY_OUTPUTS, content=_note(note), frames=[], frame_value=None)
        conn = context.conn
        run_id = context.run.id
        rows = context.archive.size if context.archive is not None else context.run.rows
        frames = [
            {
                "label": f"H-back {int(rows) - int(row['t'])} · трек {row['track']}"
                f" · {row['kind']}",
                "value": str(row["t"]),
            }
            for row in conn.execute(
                """
                SELECT t, track, kind FROM decisions
                WHERE run_id = ? AND track IS NOT NULL AND t <= ?
                ORDER BY t DESC LIMIT 200
                """,
                (run_id, context.t),
            ).fetchall()
        ]
        values = {item["value"] for item in frames}
        current = frame_value if frame_value in values else None
        if triggered != "id-history-frame":
            current = str(context.t) if str(context.t) in values else None
        decisions, hits = _history_summary(conn, run_id)
        card = context.card
        decision = card["решение"]
        sections: list = [
            dmc.SimpleGrid(
                cols=4,
                spacing="sm",
                children=[
                    dmc.Paper(
                        [
                            dmc.Text("H-back", size="xs", c="dimmed"),
                            dmc.Text(str(int(hist_back or 0)), size="lg", fw=700),
                        ],
                        p="sm",
                        radius="md",
                        withBorder=True,
                    ),
                    dmc.Paper(
                        [
                            dmc.Text("Событие", size="xs", c="dimmed"),
                            dmc.Text(str(card["событие"]), size="lg", fw=700),
                        ],
                        p="sm",
                        radius="md",
                        withBorder=True,
                    ),
                    dmc.Paper(
                        [
                            dmc.Text("Лидер", size="xs", c="dimmed"),
                            dmc.Text(
                                ", ".join(str(item) for item in card["лидер"]["треки"])
                                or "—",
                                size="lg",
                                fw=700,
                            ),
                        ],
                        p="sm",
                        radius="md",
                        withBorder=True,
                    ),
                    dmc.Paper(
                        [
                            dmc.Text("Решение", size="xs", c="dimmed"),
                            dmc.Text(
                                "отказ"
                                if decision is None or decision["трек"] is None
                                else f"трек {decision['трек']}",
                                size="lg",
                                fw=700,
                            ),
                        ],
                        p="sm",
                        radius="md",
                        withBorder=True,
                    ),
                ],
            ),
            dmc.Text("Решения запуска", size="sm", fw=700),
            dataTable(
                decisions,
                (("kind", "вид"), ("reason", "основание"), ("total", "всего")),
            ),
            dmc.Text("Сравнение процесса и события", size="sm", fw=700),
            dataTable(
                hits,
                (
                    ("horizon", "h"),
                    ("total", "исходов"),
                    ("event_hits", "событие"),
                    ("process_hits", "процесс"),
                ),
            ),
        ]
        if facts and facts.get("open") and int(facts.get("t") or 0) == context.t:
            sections.append(dmc.Text("Открытые факты h1..3", size="sm", fw=700))
            fact_rows = _facts(conn, run_id, context.t, int(rows))
            sections.append(
                dataTable(
                    fact_rows,
                    (
                        ("горизонт", "h"),
                        ("H-back", "H-back"),
                        ("трек", "трек"),
                        ("созрел", "созрел"),
                        ("процесс", "процесс"),
                        ("событие", "событие"),
                    ),
                )
                if fact_rows
                else placeholder("Факты h1..3 для этого кадра ещё не созрели")
            )
        else:
            sections.append(
                placeholder("Факты h1..3 открываются отдельно кнопкой «Открыть факты h1..3»")
            )
        return outputs(
            HISTORY_OUTPUTS,
            content=dmc.Stack(sections, gap="sm"),
            frames=frames,
            frame_value=current,
        )
    finally:
        _close(context)


def handle_history_goto(
    n_clicks: int | None,
    frame_value: str | None,
    sel_order: str | None,
    window: int | None,
    sorted_flag: bool | None,
    file_props: dict | None,
) -> object:
    """Перейти к кадру с решением: ``hist_back = N - t``."""
    if not n_clicks or not frame_value:
        return no_update
    context = resolve_view(
        int(sel_order or 1), int(window or config.STARTUP_WINDOW), 0,
        bool(sorted_flag), file_props,
    )
    try:
        rows = context.archive.size if context.archive is not None else 0
        if rows <= 0 and context.run is not None:
            rows = context.run.rows
        if rows <= 0:
            return no_update
        return max(0, int(rows) - int(frame_value))
    finally:
        _close(context)


def handle_history_facts(
    n_clicks: int | None,
    sel_order: str | None,
    window: int | None,
    hist_back: int | None,
    sorted_flag: bool | None,
    file_props: dict | None,
) -> dict:
    """Открыть факты h1..3 для текущего кадра."""
    if not n_clicks:
        return no_update
    context = resolve_view(
        int(sel_order or 1), int(window or config.STARTUP_WINDOW),
        int(hist_back or 0), bool(sorted_flag), file_props,
    )
    try:
        return {"open": True, "t": context.t}
    finally:
        _close(context)


def handle_wave(
    sel_order: str | None,
    window: int | None,
    hist_back: int | None,
    sorted_flag: bool | None,
    file_props: dict | None,
    freq: float | None,
    phase_window: int | None,
    off_tracks: Sequence[str] | None,
    disable_clicks: int | None,
    span: int = 240,
) -> tuple:
    """Суммы путей, локальная фаза и вклад отключения участников."""
    order = int(sel_order or 1)
    win = int(window or config.STARTUP_WINDOW)
    context = resolve_view(order, win, int(hist_back or 0), bool(sorted_flag), file_props)
    try:
        if context.card is None or context.run is None:
            note = context.note or "Карточка недоступна"
            return outputs(
                WAVE_OUTPUTS,
                sums=_empty_figure("Сумма путей"),
                phase=_empty_figure("Локальная фаза"),
                disable=_empty_figure("Отключение"),
                card=_note(note),
            )
        data = ru.series(
            context.conn,
            context.run.id,
            max(context.t - int(span) + 1, context.run.window),
            context.t,
        )
        span_needed = max(int(phase_window or 32), 64)
        trajectory = ru.trajectory_from_db(
            context.conn, context.run.id, context.t, span_needed
        )
        projections = wl.phase_at(
            trajectory,
            context.t,
            float(freq if freq is not None else 0.125),
            int(phase_window or 32),
        )
        total = wl.path_sum_at(trajectory, context.t)
        lines = [
            f"H-back {int(hist_back or 0)}: плюс {total.positive}, "
            f"минус {total.negative}, итого {total.total}",
            f"ячеек {total.cells}, повтор {total.repeated}",
            "кратность: "
            + ", ".join(f"{depth}×{count}" for depth, count in total.multiplicity),
        ]
        card = dmc.Stack(
            [
                dmc.Text(line, size="xs", c="dimmed")
                for line in lines
            ],
            gap=2,
        )
        disable_fig = _empty_figure("Отключение по запросу")
        if disable_clicks and off_tracks:
            tracks = tuple(sorted({int(item) for item in off_tracks}))
            result = wl.compare_disable(
                context.archive, order, win, tracks, context.t, full=trajectory
            )
            disable_fig = ru.fig_disable(result)
            card = dmc.Stack(
                [
                    card,
                    dataTable(
                        [
                            {
                                "до": result["решение_до"]["вид"],
                                "после": result["решение_после"]["вид"],
                                "трек_до": result["решение_до"]["трек"],
                                "трек_после": result["решение_после"]["трек"],
                                "изменилось": "да" if result["изменилось"] else "нет",
                                "сумма_до": result["сумма_до"],
                                "сумма_после": result["сумма_после"],
                            }
                        ],
                        (
                            ("до", "решение до"),
                            ("после", "решение после"),
                            ("трек_до", "трек до"),
                            ("трек_после", "трек после"),
                            ("изменилось", "изменилось"),
                            ("сумма_до", "сумма до"),
                            ("сумма_после", "сумма после"),
                        ),
                    ),
                ],
                gap=4,
            )
        return outputs(
            WAVE_OUTPUTS,
            sums=ru.fig_sums(data),
            phase=ru.fig_phase(projections),
            disable=disable_fig,
            card=card,
        )
    finally:
        _close(context)


def handle_observer(
    sel_order: str | None,
    window: int | None,
    hist_back: int | None,
    sorted_flag: bool | None,
    file_props: dict | None,
    horizon: str | None,
) -> object:
    """Карточка трёх методов наблюдателя, аналог и контрпример без будущего."""
    order = int(sel_order or 1)
    win = int(window or config.STARTUP_WINDOW)
    context = resolve_view(order, win, int(hist_back or 0), bool(sorted_flag), file_props)
    try:
        if context.card is None or context.run is None:
            return _note(context.note or "Карточка недоступна")
        state = context.card
        choices = (
            observer.baseline_choice(state),
            observer.frame_choice(state),
            observer.history_choice(state),
        )
        view = observer.ui_observer(
            context.conn, context.run.id, context.t, int(horizon or 1)
        )
        rows = context.archive.size if context.archive is not None else context.run.rows
        analogues = [
            {
                "H-back": int(rows) - int(item["t"]),
                "созрел": int(rows) - int(item["созрел"]),
                "исход": "—" if item["исход"] is None else ("да" if item["исход"] else "нет"),
            }
            for item in view["аналоги"]
        ]
        return dmc.Stack(
            [
                dataTable(
                    [
                        {
                            "метод": choice.agent,
                            "трек": "—" if choice.track is None else choice.track,
                            "основание": choice.reason,
                            "кандидаты": ", ".join(str(item) for item in choice.candidates),
                        }
                        for choice in choices
                    ],
                    (
                        ("метод", "метод"),
                        ("трек", "трек"),
                        ("основание", "основание"),
                        ("кандидаты", "кандидаты"),
                    ),
                ),
                dmc.Text(
                    "Аналоги без будущего: "
                    + (
                        f"контрпример H-back {int(rows) - int(view['контрпример'])}"
                        if view["контрпример"] is not None
                        else "контрпример не найден"
                    ),
                    size="xs",
                    c="dimmed",
                ),
                dataTable(
                    analogues,
                    (("H-back", "H-back"), ("созрел", "созрел"), ("исход", "исход")),
                )
                if analogues
                else placeholder("Сопоставимых аналогов с созревшим исходом нет"),
            ],
            gap="sm",
        )
    finally:
        _close(context)
