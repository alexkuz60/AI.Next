from __future__ import annotations

from dash import Dash, Input, Output, State, ctx, no_update

import blind_ui
from handlers import (
    CLICK_OUTPUTS,
    HISTORY_OUTPUTS,
    RECALC_OUTPUTS,
    TRAJECTORY_OUTPUTS,
    UPLOAD_OUTPUTS,
    WAVE_OUTPUTS,
    _view_revision,
    handle_3d,
    handle_click,
    handle_close_3d,
    handle_diff_mode,
    handle_hints,
    handle_history,
    handle_history_facts,
    handle_history_goto,
    handle_observer,
    handle_recalc,
    handle_toggle_section,
    handle_track_options,
    handle_trajectories,
    handle_upload,
    handle_wave,
    outputs,
)
from layout import sectionChevron
from state import CalcCache, FileStore

TAB_TRAJECTORIES = "trajectories"
TAB_HISTORY = "history"
TAB_WAVE = "wave"
TAB_OBSERVER = "observer"
TAB_BLIND = "blind"


def _tab_active(tab: str | None, name: str) -> bool:
    """True when the visible tab is the one this callback feeds.

    Every tab callback listens to ``id-tabs``; without this gate one switch
    recomputes all four panels, and the trajectories panel alone costs 1.5 s.
    """
    return tab == name

__all__ = [
    "CLICK_OUTPUTS",
    "HISTORY_OUTPUTS",
    "RECALC_OUTPUTS",
    "TAB_BLIND",
    "TRAJECTORY_OUTPUTS",
    "UPLOAD_OUTPUTS",
    "WAVE_OUTPUTS",
    "_view_revision",
    "blind_ui",
    "handle_3d",
    "handle_click",
    "handle_close_3d",
    "handle_diff_mode",
    "handle_history",
    "handle_history_facts",
    "handle_history_goto",
    "handle_hints",
    "handle_observer",
    "handle_recalc",
    "handle_toggle_section",
    "handle_track_options",
    "handle_trajectories",
    "handle_upload",
    "handle_wave",
    "outputs",
    "register_callbacks",
]


def register_callbacks(
    app: Dash,
    store: FileStore,
    calc_cache: CalcCache,
) -> None:
    """Register all Dash callbacks on the application instance."""

    app.clientside_callback(
        "function(v){ return Math.max(240, (v && v.h ? v.h : 900) - 160); }",
        Output("id-slider-balance", "verticalHeight"),
        Input("id-viewport", "data"),
    )

    app.clientside_callback(
        """
        function(rd, fig) {
            if (!rd || !fig || !rd[0] || rd[0].visible === undefined) {
                return window.dash_clientside.no_update;
            }
            let stored = {};
            try {
                stored = JSON.parse(window.localStorage.getItem("ai.next.layers") || "{}");
            } catch (e) {
                stored = {};
            }
            const map = Object.assign({}, stored.matrix || {});
            const vis = rd[0].visible;
            rd[1].forEach(function(i, k) {
                const tr = fig.data[i];
                if (!tr) return;
                const name = tr.uid || tr.name || String(i);
                map[name] = Array.isArray(vis) ? vis[k] : vis;
            });
            stored.matrix = map;
            window.localStorage.setItem("ai.next.layers", JSON.stringify(stored));
            return window.dash_clientside.no_update;
        }
        """,
        Output("id-layer-save", "children"),
        Input("id-matrix", "restyleData"),
        State("id-matrix", "figure"),
    )

    app.clientside_callback(
        """
        function(fig) {
            let stored = {};
            try {
                stored = JSON.parse(window.localStorage.getItem("ai.next.layers") || "{}");
            } catch (e) {
                return window.dash_clientside.no_update;
            }
            const map = stored.matrix;
            if (!fig || !map) {
                return window.dash_clientside.no_update;
            }
            const idx = [];
            const vis = [];
            fig.data.forEach(function(tr, i) {
                const name = tr.uid || tr.name || String(i);
                if (map[name] !== undefined && tr.visible !== map[name]) {
                    idx.push(i);
                    vis.push(map[name]);
                }
            });
            if (!idx.length) {
                return window.dash_clientside.no_update;
            }
            setTimeout(function() {
                const gd = document.querySelector("#id-matrix .js-plotly-plot");
                if (gd && window.Plotly) {
                    window.Plotly.restyle(gd, {visible: vis}, idx);
                }
            }, 0);
            return window.dash_clientside.no_update;
        }
        """,
        Output("id-layer-apply", "children"),
        Input("id-matrix", "figure"),
    )

    @app.callback(
        Output("id-matrix", "figure", allow_duplicate=True),
        Output("id-calc-store", "data", allow_duplicate=True),
        Output("id-file-props-store", "data", allow_duplicate=True),
        Output("id-order-select", "data"),
        Output("id-order-select", "value"),
        Output("id-track-select", "data"),
        Output("id-track-select", "value"),
        Output("id-info-card", "children", allow_duplicate=True),
        Output("id-matrix-size", "max"),
        Output("id-matrix-size", "value"),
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
            contents,
            filename,
            sorted_flag,
            file_props,
            store,
            calc_cache,
        )

    @app.callback(
        Output("id-matrix", "figure", allow_duplicate=True),
        Output("id-calc-store", "data", allow_duplicate=True),
        Output("id-info-card", "children", allow_duplicate=True),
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
        Input("id-switch-group", "checked"),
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
        group,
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
            selected_cells,
            group=group,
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
        State("id-order-select", "value"),
        prevent_initial_call=True,
    )
    def update_level_on_click(click_data, slider_val, calc_store, file_props, cells, sel_order):
        return handle_click(
            click_data,
            slider_val,
            calc_store,
            calc_cache,
            file_props,
            cells,
            int(sel_order or 1),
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
        Output("id-graph-collapse", "opened"),
        Output("id-but-toggle-graph", "children"),
        Output("id-splitter-col", "style"),
        Input("id-but-toggle-graph", "n_clicks"),
        State("id-graph-collapse", "opened"),
        prevent_initial_call=True,
    )
    def toggle_graph(n_clicks, graph_open):
        opened = handle_toggle_section(n_clicks, graph_open, ctx.triggered_id)
        style = {"height": "calc(100vh - 140px)"} if opened else {"display": "none"}
        return opened, sectionChevron(opened), style

    @app.callback(
        Output("id-hints", "children"),
        Input("id-calc-store", "data"),
        Input("id-window-select", "value"),
        State("id-file-props-store", "data"),
        State("id-order-select", "value"),
        State("id-hist-back", "value"),
        State("id-track-select", "value"),
        State("id-switch-sort", "checked"),
    )
    def update_hints(
        calc_store,
        window,
        file_props,
        sel_order,
        hist_back,
        sel_track,
        sorted_flag,
    ):
        return handle_hints(
            calc_store,
            file_props,
            sel_order,
            window,
            hist_back,
            sel_track,
            sorted_flag,
        )

    @app.callback(
        Output("id-traj-path", "figure"),
        Output("id-traj-joint", "figure"),
        Output("id-traj-comp", "figure"),
        Output("id-traj-peaks", "figure"),
        Output("id-traj-scenarios", "children"),
        Output("id-traj-decision", "children"),
        Output("id-traj-archive", "children"),
        Input("id-tabs", "value"),
        Input("id-order-select", "value"),
        Input("id-window-select", "value"),
        Input("id-hist-back", "value"),
        Input("id-track-select", "value"),
        Input("id-switch-sort", "checked"),
        Input("id-matrix-size", "value"),
        State("id-file-props-store", "data"),
    )
    def update_trajectories(
        _tab,
        sel_order,
        window,
        hist_back,
        sel_track,
        sorted_flag,
        m_size,
        file_props,
    ):
        if not _tab_active(_tab, TAB_TRAJECTORIES):
            return (no_update,) * len(TRAJECTORY_OUTPUTS)
        entry = store.get((file_props or {}).get("upload_id"))
        return handle_trajectories(
            sel_order,
            window,
            hist_back,
            sel_track,
            sorted_flag,
            file_props,
            data=None if entry is None else entry.data_for(bool(sorted_flag)),
            m_size=m_size,
        )

    @app.callback(
        Output("id-cards-collapse", "opened"),
        Output("id-but-toggle-cards", "children"),
        Input("id-but-toggle-cards", "n_clicks"),
        State("id-cards-collapse", "opened"),
        prevent_initial_call=True,
    )
    def toggle_cards(n_clicks, opened):
        opened = handle_toggle_section(n_clicks, opened, ctx.triggered_id)
        return opened, sectionChevron(opened)

    @app.callback(
        Output("id-history-content", "children"),
        Output("id-history-frame", "data"),
        Output("id-history-frame", "value"),
        Input("id-tabs", "value"),
        Input("id-order-select", "value"),
        Input("id-window-select", "value"),
        Input("id-hist-back", "value"),
        Input("id-switch-sort", "checked"),
        Input("id-history-frame", "value"),
        Input("id-facts-store", "data"),
        State("id-file-props-store", "data"),
    )
    def update_history(
        _tab,
        sel_order,
        window,
        hist_back,
        sorted_flag,
        frame_value,
        facts,
        file_props,
    ):
        if not _tab_active(_tab, TAB_HISTORY):
            return (no_update,) * len(HISTORY_OUTPUTS)
        return handle_history(
            sel_order,
            window,
            hist_back,
            sorted_flag,
            file_props,
            frame_value,
            facts,
            ctx.triggered_id,
        )

    @app.callback(
        Output("id-hist-back", "value"),
        Input("id-but-history-goto", "n_clicks"),
        State("id-history-frame", "value"),
        State("id-order-select", "value"),
        State("id-window-select", "value"),
        State("id-switch-sort", "checked"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def goto_frame(n_clicks, frame_value, sel_order, window, sorted_flag, file_props):
        return handle_history_goto(
            n_clicks, frame_value, sel_order, window, sorted_flag, file_props
        )

    @app.callback(
        Output("id-facts-store", "data"),
        Input("id-but-history-facts", "n_clicks"),
        State("id-order-select", "value"),
        State("id-window-select", "value"),
        State("id-hist-back", "value"),
        State("id-switch-sort", "checked"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def open_facts(n_clicks, sel_order, window, hist_back, sorted_flag, file_props):
        return handle_history_facts(
            n_clicks, sel_order, window, hist_back, sorted_flag, file_props
        )

    @app.callback(
        Output("id-wave-sums", "figure"),
        Output("id-wave-phase", "figure"),
        Output("id-wave-disable", "figure"),
        Output("id-wave-card", "children"),
        Input("id-tabs", "value"),
        Input("id-order-select", "value"),
        Input("id-window-select", "value"),
        Input("id-hist-back", "value"),
        Input("id-switch-sort", "checked"),
        Input("id-wave-freq", "value"),
        Input("id-wave-window", "value"),
        Input("id-wave-off", "value"),
        Input("id-but-wave-disable", "n_clicks"),
        State("id-file-props-store", "data"),
    )
    def update_wave(
        _tab,
        sel_order,
        window,
        hist_back,
        sorted_flag,
        freq,
        phase_window,
        off_tracks,
        disable_clicks,
        file_props,
    ):
        if not _tab_active(_tab, TAB_WAVE):
            return (no_update,) * len(WAVE_OUTPUTS)
        return handle_wave(
            sel_order,
            window,
            hist_back,
            sorted_flag,
            file_props,
            freq,
            phase_window,
            off_tracks,
            disable_clicks,
        )

    @app.callback(
        Output("id-observer-content", "children"),
        Input("id-tabs", "value"),
        Input("id-order-select", "value"),
        Input("id-window-select", "value"),
        Input("id-hist-back", "value"),
        Input("id-switch-sort", "checked"),
        Input("id-observer-horizon", "value"),
        State("id-file-props-store", "data"),
    )
    def update_observer(
        _tab,
        sel_order,
        window,
        hist_back,
        sorted_flag,
        horizon,
        file_props,
    ):
        if not _tab_active(_tab, TAB_OBSERVER):
            return no_update
        return handle_observer(
            sel_order,
            window,
            hist_back,
            sorted_flag,
            file_props,
            horizon,
        )

    @app.callback(
        Output("id-track-select", "data", allow_duplicate=True),
        Input("id-order-select", "value"),
        State("id-file-props-store", "data"),
        State("id-hist-back", "value"),
        prevent_initial_call=True,
    )
    def sync_track_options(sel_order, file_props, hist_back):
        return handle_track_options(file_props, hist_back, sel_order, store)

    @app.callback(
        Output("id-blind-store", "data", allow_duplicate=True),
        Output("id-blind-draft", "data", allow_duplicate=True),
        Output("id-blind-series", "data"),
        Output("id-blind-series", "value"),
        Output("id-blind-series", "disabled", allow_duplicate=True),
        Output("id-blind-track", "data"),
        Output("id-blind-track", "value"),
        Output("id-blind-chips", "children", allow_duplicate=True),
        Output("id-blind-excluded", "value"),
        Output("id-blind-candidates", "value", allow_duplicate=True),
        Output("id-blind-candidates", "disabled", allow_duplicate=True),
        Output("id-blind-thin", "checked"),
        Output("id-blind-result", "children"),
        Output("id-blind-error", "children", allow_duplicate=True),
        Output("id-blind-error", "style", allow_duplicate=True),
        Output("id-but-blind-save", "disabled", allow_duplicate=True),
        Output("id-but-blind-next", "disabled", allow_duplicate=True),
        Output("id-blind-progress", "children"),
        Input("id-tabs", "value"),
        Input("id-file-props-store", "data"),
        Input("id-but-blind-next", "n_clicks"),
        State("id-blind-store", "data"),
        State("id-blind-series", "value"),
        State("id-blind-track", "value"),
        prevent_initial_call=True,
    )
    def open_blind(_tab, file_props, _next_clicks, blind_store, series_value, track_value):
        if not _tab_active(_tab, TAB_BLIND):
            return (no_update,) * len(blind_ui.OPEN_OUTPUTS)
        entry = store.get((file_props or {}).get("upload_id"))
        return blind_ui.handle_open(
            file_props,
            blind_store,
            series_value,
            track_value,
            entry,
            ctx.triggered_id,
        )

    @app.callback(
        Output("id-blind-draft", "data", allow_duplicate=True),
        Output("id-blind-error", "children", allow_duplicate=True),
        Output("id-blind-error", "style", allow_duplicate=True),
        Input("id-blind-click-store", "data"),
        Input("id-blind-series", "value"),
        State("id-blind-store", "data"),
        State("id-blind-draft", "data"),
        State("id-blind-excluded", "value"),
        State("id-blind-thin", "checked"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def blind_click(click_data, series, blind_store, draft, excluded, thin, file_props):
        entry = store.get((file_props or {}).get("upload_id"))
        return blind_ui.handle_click(
            click_data,
            series,
            blind_store,
            draft,
            excluded,
            thin,
            entry,
            ctx.triggered_id,
        )

    @app.callback(
        Output("id-blind-matrix", "figure"),
        Output("id-blind-points", "children"),
        Input("id-blind-store", "data"),
        Input("id-blind-draft", "data"),
        Input("id-blind-series", "value"),
        Input("id-blind-excluded", "value"),
        Input("id-blind-thin", "checked"),
        Input("id-blind-track", "value"),
        State("id-file-props-store", "data"),
    )
    def blind_figure(blind_store, draft, series, excluded, thin, track, file_props):
        entry = store.get((file_props or {}).get("upload_id"))
        return blind_ui.handle_figure(
            blind_store, draft, series, excluded, thin, track, entry
        )

    @app.callback(
        Output("id-blind-count", "children"),
        Output("id-blind-candidates", "data"),
        Output("id-blind-candidates", "value", allow_duplicate=True),
        Input("id-blind-excluded", "value"),
        State("id-blind-candidates", "value"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def blind_count(excluded, candidates, file_props):
        return blind_ui.handle_count(excluded, candidates, file_props)

    @app.callback(
        Output("id-blind-store", "data", allow_duplicate=True),
        Output("id-blind-result", "children", allow_duplicate=True),
        Output("id-blind-error", "children", allow_duplicate=True),
        Output("id-blind-error", "style", allow_duplicate=True),
        Output("id-blind-series", "disabled", allow_duplicate=True),
        Output("id-blind-chips", "children", allow_duplicate=True),
        Output("id-blind-candidates", "disabled", allow_duplicate=True),
        Output("id-but-blind-save", "disabled", allow_duplicate=True),
        Output("id-but-blind-next", "disabled", allow_duplicate=True),
        Input("id-but-blind-save", "n_clicks"),
        State("id-blind-store", "data"),
        State("id-blind-draft", "data"),
        State("id-blind-excluded", "value"),
        State("id-blind-candidates", "value"),
        State("id-blind-thin", "checked"),
        State("id-blind-series", "value"),
        State("id-file-props-store", "data"),
        prevent_initial_call=True,
    )
    def blind_save(
        n_clicks,
        blind_store,
        draft,
        excluded,
        candidates,
        thin,
        series,
        file_props,
    ):
        entry = store.get((file_props or {}).get("upload_id"))
        return blind_ui.handle_save(
            n_clicks,
            blind_store,
            draft,
            excluded,
            candidates,
            thin,
            series,
            file_props,
            entry,
        )
