from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
from dash import Dash, Input, Output, Patch, State, ctx, no_update

import analyze_markers as am
import collect_markers
import config
import libcore as lc
import libdatas as ld
import libgraphs as lg
import pipeline
from layout import fileInfoCard, historyContent, mode_icon, mrTableData
from markers_store import MarkerStore, archive_digest
from state import CalcCache, FileEntry, FileStore, HistoryCache

NO_UPDATE_15 = (no_update,) * 15
NO_UPDATE_10 = (no_update,) * 10

# Triggers that move the matrix window: the picked cells no longer apply.
CELL_RESET_TRIGGERS = ("id-order-select", "id-hist-back")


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


def _balance_patch(balance: float) -> Patch:
    """Patch only the subplot row heights for a new balance value."""
    top, bottom = lg.subplot_domains([1.0 - balance, balance])
    patch = Patch()
    patch["layout"]["yaxis"]["domain"] = top
    patch["layout"]["yaxis2"]["domain"] = bottom
    patch["layout"]["annotations"][1]["y"] = bottom[1]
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
    index = lg.matrix_trace_index(core.calc_f, "track")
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
    diff_deep = lc.matchDiffDeep(deep, core.deep_mode)
    fft_y = core.levels_fft[deep]["fft_y"]
    patch["data"][0]["y"] = fft_y[0].tolist()
    patch["data"][1]["y"] = fft_y[1].tolist()
    patch["data"][2]["y"] = core.diff_waves[:, diff_deep].tolist()
    patch["data"][3]["y"] = core.matrix_levels[:, deep].tolist()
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


def handle_upload(
    contents: str | None,
    filename: str | None,
    sorted_flag: bool | None,
    file_props: dict | None,
    store: FileStore,
    calc_cache: CalcCache,
    marker_store: MarkerStore | None = None,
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
        track_num = ld.autoSelectNextTrack(csv_arr, h_back, order)
        track_num = max(0, min(track_num, max_nums - 1))

        deep_mode = int((file_props or {}).get("deep_mode", 0))
        deep = max(0, int((file_props or {}).get("deep", 0)))

        upload_id = store.put(
            FileEntry(filename=filename, data=csv_arr, nums=max_nums, orders=max_order)
        )
        order_data = csv_arr[h_back: h_back + matrix_size, order]
        win_tracks = [
            ld.winnerTrack(csv_arr, h_back, o) for o in range(max_order)
        ]
        win_track = win_tracks[order]
        other_win_tracks = [
            track
            for idx, track in enumerate(win_tracks)
            if idx != order and track is not None
        ]
        core = pipeline.compute_core(
            order_data,
            matrix_size,
            max_nums,
            track_num,
            deep_mode,
            marker_resolver=marker_store.resolve if marker_store else None,
        )
        deep = min(deep, len(core.levels_fft) - 1)
        repeated_track = (
            win_track
            if win_track is not None
            and order_data.size
            and int(order_data[0]) == win_track
            else None
        )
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
        fig_matrix, fig_chances = pipeline.build_figures(
            core,
            [0.5, 0.5],
            deep,
            deep_mode,
            win_track,
            other_win_tracks,
            _view_revision({"upload_id": upload_id}, order, h_back, matrix_size, sorted_flag),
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
        return (
            fig_matrix,
            fig_chances,
            {"calc_id": calc_id, "track_num": track_num},
            props,
            orders_list,
            "1",
            ld.setTrackList(track_num, max_nums, h_back, win_track),
            str(track_num + 1),
            fileInfoCard(filename, matrix_max, max_order, max_nums, core.calc_time),
            matrix_max - h_back,
            matrix_size,
            mrTableData(core.mr_table, win_track, core.track_max_deep),
            error_text,
            error_style,
            [],
        )
    except Exception as exc:
        error_text, error_style = _error(f"Не удалось загрузить файл: {exc}")
        return (no_update,) * 12 + (error_text, error_style, no_update)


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
    marker_store: MarkerStore | None = None,
    selected_cells: Sequence[Sequence[int]] | None = None,
) -> tuple:
    """Recalculate figures when any matrix parameter changes.

    Window changes rebuild both figures.  Track, balance and depth changes only
    patch the affected traces/axes, so the heatmaps are not re-sent.  Picked
    cells are cleared when the window moves and pruned when it shrinks.
    """
    if not triggered_id or not file_props:
        return NO_UPDATE_10

    entry = store.get(file_props.get("upload_id"))
    if entry is None:
        error_text, error_style = _error("Файл не найден, загрузите CSV заново")
        return (no_update,) * 7 + (error_text, error_style, no_update)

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

        data = np.sort(entry.data, axis=1) if sorted_flag else entry.data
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
        core = replace(core, track_num=track_num)
        deep = min(deep, len(core.levels_fft) - 1)
        calc_id = calc_cache.put(core, key=key)
        cells = (
            []
            if triggered_id in CELL_RESET_TRIGGERS
            else _prune_cells(selected_cells, m_size, len(core.levels_fft))
        )

        if triggered_id in VIEW_TRIGGERS:
            if triggered_id == "id-track-select":
                return (
                    _track_patch(core, deep, track_num, balance, cells),
                    no_update,
                    {"calc_id": calc_id, "track_num": track_num},
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    cells,
                )
            if triggered_id == "id-slider-balance":
                return (_balance_patch(balance),) + (no_update,) * 8 + (cells,)
            if deep == int(file_props.get("deep", 0)):
                return NO_UPDATE_10
            return (
                _deep_patch(core, deep, track_num, balance, cells),
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                {**file_props, "deep": deep},
                cells,
            )

        win_tracks = [
            ld.winnerTrack(data, h_back, o) for o in range(entry.orders)
        ]
        win_track = win_tracks[order]
        other_win_tracks = [
            track
            for idx, track in enumerate(win_tracks)
            if idx != order and track is not None
        ]

        repeated_track = (
            win_track
            if win_track is not None
            and order_data.size
            and int(order_data[0]) == win_track
            else None
        )
        if marker_store is not None:
            marker_store.save_core(
                core,
                archive=entry.filename,
                archive_hash=archive_digest(data),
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
        )

        error_text, error_style = _ok()
        return (
            fig_matrix,
            fig_chances,
            {"calc_id": calc_id, "track_num": track_num},
            fileInfoCard(
                entry.filename, rows, entry.orders, entry.nums, core.calc_time
            ),
            mrTableData(core.mr_table, win_track, core.track_max_deep),
            ld.setTrackList(track_num, entry.nums, h_back, win_track),
            error_text,
            error_style,
            {**file_props, "deep": deep},
            cells,
        )
    except Exception as exc:
        error_text, error_style = _error(f"Ошибка пересчёта: {exc}")
        return (no_update,) * 7 + (error_text, error_style, no_update)


def handle_click(
    click_data: dict | None,
    slider_val: float | None,
    calc_store: dict | None,
    calc_cache: CalcCache,
    file_props: dict | None,
    selected_cells: Sequence[Sequence[int]] | None = None,
) -> tuple:
    """Handle a click on the matrix figure.

    A plain click selects the depth level, a Ctrl+click toggles a white mark on
    the matrix cell under the cursor.  Returns the patch, the new depth, the
    updated file properties and the picked cells.
    """
    if not click_data or "points" not in click_data or not calc_store or not file_props:
        return no_update, no_update, no_update, no_update

    point = click_data["points"][0]
    if int(point.get("curveNumber", 0)) < lg.WAVE_TRACE_COUNT:
        return no_update, no_update, no_update, no_update

    core = calc_cache.get(calc_store.get("calc_id"))
    if core is None:
        return no_update, no_update, no_update, no_update

    balance = min(1.0, max(0.1, float(slider_val or 0.5)))
    track_num = int(calc_store.get("track_num", core.track_num))
    track_num = max(0, min(track_num, len(core.tracks_points) - 1))
    core = replace(core, track_num=track_num)
    deep = max(0, min(int(file_props.get("deep", 0)), len(core.levels_fft) - 1))
    cells = _prune_cells(selected_cells, core.matrix_size, len(core.levels_fft))

    if click_data.get("ctrl"):
        try:
            cell = [int(round(float(point["x"]))), int(round(float(point["y"])))]
        except (KeyError, TypeError, ValueError):
            return no_update, no_update, no_update, no_update
        if not (
            0 <= cell[0] < core.matrix_size
            and 0 <= cell[1] < len(core.levels_fft)
        ):
            return no_update, no_update, no_update, no_update
        cells = (
            [item for item in cells if item != cell]
            if cell in cells
            else cells + [cell]
        )
        return (
            _cell_patch(core, deep, track_num, balance, cells),
            no_update,
            no_update,
            cells,
        )

    deep = int(point.get("y", 0))
    if not 0 <= deep < len(core.levels_fft):
        return no_update, no_update, no_update, no_update

    return (
        _deep_patch(core, deep, track_num, balance, cells),
        deep,
        {**file_props, "deep": deep},
        no_update,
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


def handle_history(
    marker_store: MarkerStore | None,
    order_value: str | None,
    min_matrices: int | None,
    bucket: int = 100,
    split_hist: int = 500,
    cache: HistoryCache | None = None,
) -> list:
    """Build the aggregated history tab from the marker database.

    Results are cached per filter combination until the database changes.
    """
    if marker_store is None:
        return [dmc.Alert("Хранилище маркеров недоступно", color="red")]

    threshold = max(1, int(min_matrices or 1))
    key = (str(order_value), threshold, int(bucket), int(split_hist))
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
        "q_value",
    ]
    display = table.head(40)[columns] if not table.empty else pd.DataFrame(columns=columns)
    freq_df = am.freq_table(df, 1) if not df.empty else pd.DataFrame()
    combo_df = am.freq_combo_table(df) if not df.empty else pd.DataFrame()
    holdout_df = (
        am.holdout_table(df, split_hist, threshold, 15)
        if not df.empty
        else pd.DataFrame()
    )
    cross_df = (
        am.cross_order_table(df, threshold, 5)
        if not df.empty
        else pd.DataFrame()
    )
    robust_df = (
        am.robustness_table(df, threshold, 15)
        if not df.empty
        else pd.DataFrame()
    )
    children = historyContent(
        summary,
        display,
        fig_fav,
        fig_depth,
        freq_df=freq_df,
        combo_df=combo_df,
        deep_df=deep_df,
        holdout_df=holdout_df,
        cross_df=cross_df,
        robust_df=robust_df,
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


def register_callbacks(
    app: Dash,
    store: FileStore,
    calc_cache: CalcCache,
    marker_store: MarkerStore | None = None,
    history_cache: HistoryCache | None = None,
) -> None:
    """Register all Dash callbacks on the application instance."""

    @app.callback(
        Output("id-matrix", "figure", allow_duplicate=True),
        Output("id-chances", "figure", allow_duplicate=True),
        Output("id-calc-store", "data", allow_duplicate=True),
        Output("id-file-props-store", "data", allow_duplicate=True),
        Output("id-order-select", "data"),
        Output("id-order-select", "value"),
        Output("id-track-select", "data"),
        Output("id-track-select", "value"),
        Output("id-info-card", "children", allow_duplicate=True),
        Output("id-matrix-size", "max"),
        Output("id-matrix-size", "value"),
        Output("id-mr-table", "children", allow_duplicate=True),
        Output("id-error", "children", allow_duplicate=True),
        Output("id-error", "style", allow_duplicate=True),
        Output("id-cell-store", "data", allow_duplicate=True),
        Input("id-upload", "contents"),
        State("id-upload", "filename"),
        State("id-switch-sort", "checked"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def upload_file(contents, filename, sorted_flag, file_props):
        return handle_upload(
            contents, filename, sorted_flag, file_props, store, calc_cache, marker_store
        )

    @app.callback(
        Output("id-matrix", "figure", allow_duplicate=True),
        Output("id-chances", "figure", allow_duplicate=True),
        Output("id-calc-store", "data", allow_duplicate=True),
        Output("id-info-card", "children", allow_duplicate=True),
        Output("id-mr-table", "children", allow_duplicate=True),
        Output("id-track-select", "data", allow_duplicate=True),
        Output("id-error", "children", allow_duplicate=True),
        Output("id-error", "style", allow_duplicate=True),
        Output("id-file-props-store", "data", allow_duplicate=True),
        Output("id-cell-store", "data", allow_duplicate=True),
        Input("id-but-recalc", "n_clicks"),
        Input("id-order-select", "value"),
        Input("id-hist-back", "value"),
        Input("id-matrix-size", "value"),
        Input("id-slider-balance", "value"),
        Input("id-track-select", "value"),
        Input("id-switch-sort", "checked"),
        Input("id-switch-calc-matrix-f", "checked"),
        Input("id-markov-deep", "value"),
        State("id-file-props-store", "data"),
        State("id-cell-store", "data"),
        prevent_initial_call=True,
    )
    def recalc_matrix(
        n_clicks,
        sel_order,
        hist_back,
        m_size,
        slider_val,
        sel_track,
        sorted_flag,
        calc_f,
        deep,
        file_props,
        selected_cells,
    ):
        return handle_recalc(
            ctx.triggered_id,
            n_clicks,
            sel_order,
            hist_back,
            m_size,
            slider_val,
            sel_track,
            sorted_flag,
            calc_f,
            deep,
            file_props,
            store,
            calc_cache,
            marker_store,
            selected_cells,
        )

    @app.callback(
        Output("id-matrix", "figure", allow_duplicate=True),
        Output("id-markov-deep", "value", allow_duplicate=True),
        Output("id-file-props-store", "data", allow_duplicate=True),
        Output("id-cell-store", "data", allow_duplicate=True),
        Input("id-matrix-click-store", "data"),
        State("id-slider-balance", "value"),
        State("id-calc-store", "data"),
        State("id-file-props-store", "data"),
        State("id-cell-store", "data"),
        prevent_initial_call=True,
    )
    def update_level_on_click(click_data, slider_val, calc_store, file_props, cells):
        return handle_click(
            click_data, slider_val, calc_store, calc_cache, file_props, cells
        )

    @app.callback(
        Output("id-file-props-store", "data", allow_duplicate=True),
        Output("id-but-diff-mode", "children"),
        Input("id-mode-stazis", "n_clicks"),
        Input("id-mode-deep", "n_clicks"),
        Input("id-mode-smart", "n_clicks"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def set_diff_mode(mode0, mode1, mode2, file_props):
        return handle_diff_mode(mode0, mode1, mode2, file_props, ctx.triggered_id)

    @app.callback(
        Output("id-foot-drawer", "opened"),
        Input("id-but-view-foot-drawer", "n_clicks"),
        State("id-foot-drawer", "opened"),
        prevent_initial_call=True,
    )
    def toggle_foot_drawer(n_clicks, is_open):
        return handle_toggle_drawer(n_clicks, is_open)

    @app.callback(
        Output("id-3d-modal", "opened", allow_duplicate=True),
        Output("id-3d-graph", "figure"),
        Input("id-but-view-3d", "n_clicks"),
        State("id-calc-store", "data"),
        prevent_initial_call=True,
    )
    def view_3d_surface(n_clicks, calc_store):
        return handle_3d(n_clicks, calc_store, calc_cache)

    @app.callback(
        Output("id-3d-modal", "opened", allow_duplicate=True),
        Input("id-3d-close", "n_clicks"),
        prevent_initial_call=True,
    )
    def close_3d_modal(n_clicks):
        return handle_close_3d(n_clicks)

    @app.callback(
        Output("id-history-content", "children"),
        Output("id-error", "children", allow_duplicate=True),
        Output("id-error", "style", allow_duplicate=True),
        Input("id-but-collect", "n_clicks"),
        Input("id-but-history-refresh", "n_clicks"),
        Input("id-tabs", "value"),
        Input("id-history-order", "value"),
        Input("id-history-min", "value"),
        State("id-matrix-hist", "value"),
        State("id-matrix-size", "value"),
        State("id-order-select", "value"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def update_history(
        n_collect,
        _n_refresh,
        _tab,
        order_value,
        min_matrices,
        matrix_hist,
        m_size,
        sel_order,
        file_props,
    ):
        if ctx.triggered_id == "id-but-collect":
            return handle_collect(
                n_collect,
                matrix_hist,
                m_size,
                sel_order,
                file_props,
                store,
                marker_store,
                min_matrices,
                history_cache,
            )
        if ctx.triggered_id == "id-tabs" and _tab != "history":
            return no_update, no_update, no_update
        return (
            handle_history(
                marker_store, order_value, min_matrices, cache=history_cache
            ),
            no_update,
            no_update,
        )

    @app.callback(
        Output("id-clear-db-modal", "opened"),
        Input("id-but-clear-db", "n_clicks"),
        prevent_initial_call=True,
    )
    def open_clear_db(n_clicks):
        return bool(n_clicks)

    @app.callback(
        Output("id-clear-db-modal", "opened", allow_duplicate=True),
        Output("id-history-content", "children", allow_duplicate=True),
        Input("id-but-clear-confirm", "n_clicks"),
        Input("id-but-clear-cancel", "n_clicks"),
        State("id-history-min", "value"),
        prevent_initial_call=True,
    )
    def clear_db(confirm_clicks, cancel_clicks, min_matrices):
        return handle_clear_db(
            confirm_clicks,
            cancel_clicks,
            ctx.triggered_id,
            marker_store,
            min_matrices,
            history_cache,
        )
