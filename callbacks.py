from __future__ import annotations

from dash import Dash, Input, Output, State, ctx, no_update

from handlers import (
    CLICK_OUTPUTS,
    RECALC_OUTPUTS,
    UPLOAD_OUTPUTS,
    _view_revision,
    handle_3d,
    handle_chances,
    handle_chances_gate,
    handle_clear_db,
    handle_click,
    handle_close_3d,
    handle_collect,
    handle_diff_mode,
    handle_hints,
    handle_history,
    handle_prognosis,
    handle_recalc,
    handle_toggle_drawer,
    handle_toggle_section,
    handle_track_options,
    handle_upload,
    outputs,
    sync_chance_methods,
)
from layout import sectionChevron
from markers_store import MarkerStore
from state import CalcCache, ChancesCache, FileStore, HistoryCache, PrognosisCache

__all__ = [
    "CLICK_OUTPUTS",
    "RECALC_OUTPUTS",
    "UPLOAD_OUTPUTS",
    "_view_revision",
    "handle_3d",
    "handle_chances",
    "handle_chances_gate",
    "handle_clear_db",
    "handle_click",
    "handle_close_3d",
    "handle_collect",
    "handle_diff_mode",
    "handle_hints",
    "handle_history",
    "handle_prognosis",
    "handle_recalc",
    "handle_toggle_drawer",
    "handle_toggle_section",
    "handle_track_options",
    "handle_upload",
    "outputs",
    "register_callbacks",
    "sync_chance_methods",
]


def register_callbacks(
    app: Dash,
    store: FileStore,
    calc_cache: CalcCache,
    marker_store: MarkerStore | None = None,
    history_cache: HistoryCache | None = None,
    chances_cache: ChancesCache | None = None,
    prognosis_cache: PrognosisCache | None = None,
) -> None:
    """Register all Dash callbacks on the application instance."""

    app.clientside_callback(
        "function(v){ return Math.max(240, (v && v.h ? v.h : 900) - 160); }",
        Output("id-slider-balance", "verticalHeight"),
        Input("id-viewport", "data"),
    )

    app.clientside_callback(
        """
        function(rdM, rdP, rdC, figM, figP, figC) {
            let stored = {};
            try {
                stored = JSON.parse(window.localStorage.getItem("ai.next.layers") || "{}");
            } catch (e) {
                stored = {};
            }
            const pairs = [
                ["matrix", rdM, figM],
                ["prognosis", rdP, figP],
                ["chances", rdC, figC],
            ];
            let changed = false;
            for (const [key, rd, fig] of pairs) {
                if (!rd || !fig || !rd[0] || rd[0].visible === undefined) continue;
                const idx = rd[1];
                const vis = rd[0].visible;
                const map = Object.assign({}, stored[key] || {});
                idx.forEach(function(i, k) {
                    const tr = fig.data[i];
                    if (!tr) return;
                    const name = tr.uid || tr.name || String(i);
                    const value = Array.isArray(vis) ? vis[k] : vis;
                    if (map[name] !== value) { map[name] = value; changed = true; }
                });
                stored[key] = map;
            }
            if (changed) {
                window.localStorage.setItem("ai.next.layers", JSON.stringify(stored));
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("id-layer-save", "children"),
        Input("id-matrix", "restyleData"),
        Input("id-prognosis", "restyleData"),
        Input("id-chances", "restyleData"),
        State("id-matrix", "figure"),
        State("id-prognosis", "figure"),
        State("id-chances", "figure"),
    )

    app.clientside_callback(
        """
        function(figM, figP, figC) {
            let stored = {};
            try {
                stored = JSON.parse(window.localStorage.getItem("ai.next.layers") || "{}");
            } catch (e) {
                return window.dash_clientside.no_update;
            }
            const specs = [
                ["matrix", "id-matrix", figM],
                ["prognosis", "id-prognosis", figP],
                ["chances", "id-chances", figC],
            ];
            for (const [key, gid, fig] of specs) {
                const map = stored[key];
                if (!fig || !map) continue;
                const idx = [];
                const vis = [];
                fig.data.forEach(function(tr, i) {
                    const name = tr.uid || tr.name || String(i);
                    if (map[name] !== undefined && tr.visible !== map[name]) {
                        idx.push(i);
                        vis.push(map[name]);
                    }
                });
                if (!idx.length) continue;
                setTimeout(function() {
                    const gd = document.querySelector("#" + gid + " .js-plotly-plot");
                    if (gd && window.Plotly) {
                        window.Plotly.restyle(gd, {visible: vis}, idx);
                    }
                }, 0);
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("id-layer-apply", "children"),
        Input("id-matrix", "figure"),
        Input("id-prognosis", "figure"),
        Input("id-chances", "figure"),
    )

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
        State("id-chances-methods", "value"),
        State("id-chances-all-orders", "checked"),
        prevent_initial_call=True,
    )
    def upload_file(contents, filename, sorted_flag, file_props, methods, all_orders):
        return handle_upload(
            contents,
            filename,
            sorted_flag,
            file_props,
            store,
            calc_cache,
            marker_store,
            methods,
            bool(all_orders),
            chances_cache,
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
        Output("id-chances-gate-store", "data", allow_duplicate=True),
        Input("id-but-recalc", "n_clicks"),
        Input("id-but-reset-off", "n_clicks"),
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
        State("id-chances-methods", "value"),
        State("id-chances-all-orders", "checked"),
        State("id-chances-gate-store", "data"),
        prevent_initial_call=True,
    )
    def recalc_matrix(
        n_clicks,
        reset_clicks,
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
        methods,
        all_orders,
        gate_state,
    ):
        gate_state = gate_state or {}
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
            methods,
            bool(all_orders),
            chances_cache,
            gate=gate_state.get("gate"),
            off_tracks=gate_state.get("off") or (),
        )

    @app.callback(
        Output("id-chances-methods", "data"),
        Output("id-chances-methods", "value", allow_duplicate=True),
        Input("id-cell-store", "data"),
        Input("id-order-select", "value"),
        State("id-chances-methods", "value"),
        prevent_initial_call=True,
    )
    def sync_methods(cells, sel_order, methods):
        return sync_chance_methods(cells, methods, int(sel_order or 1))

    @app.callback(
        Output("id-chances", "figure", allow_duplicate=True),
        Input("id-chances-methods", "value"),
        Input("id-chances-all-orders", "checked"),
        Input("id-chances-bands", "checked"),
        Input("id-chances-gate-store", "data"),
        Input("id-cell-store", "data"),
        Input("id-order-select", "value"),
        State("id-calc-store", "data"),
        State("id-file-props-store", "data"),
        State("id-hist-back", "value"),
        State("id-matrix-size", "value"),
        prevent_initial_call="initial_duplicate",
    )
    def update_chances(
        methods,
        all_orders,
        show_bands,
        gate_state,
        cells,
        sel_order,
        calc_store,
        file_props,
        hist_back,
        m_size,
    ):
        gate_state = gate_state or {}
        return handle_chances(
            methods,
            all_orders,
            cells,
            calc_store,
            sel_order,
            file_props,
            hist_back,
            m_size,
            calc_cache,
            store,
            chances_cache,
            gate=gate_state.get("gate"),
            dim_below=bool(gate_state.get("dim")),
            show_bands=show_bands is not False,
            off_tracks=gate_state.get("off") or (),
        )

    @app.callback(
        Output("id-chances-gate-store", "data"),
        Input("id-chances-click-store", "data"),
        State("id-chances-gate-store", "data"),
        prevent_initial_call=True,
    )
    def chances_gate(click_data, current):
        return handle_chances_gate(click_data, current)

    @app.callback(
        Output("id-track-select", "data", allow_duplicate=True),
        Input("id-chances-gate-store", "data"),
        State("id-file-props-store", "data"),
        State("id-hist-back", "value"),
        State("id-order-select", "value"),
        prevent_initial_call=True,
    )
    def sync_track_options(gate_state, file_props, hist_back, sel_order):
        return handle_track_options(gate_state, file_props, hist_back, sel_order, store)

    @app.callback(
        Output("id-prognosis", "figure"),
        Input("id-calc-store", "data"),
        Input("id-file-props-store", "data"),
        Input("id-matrix-size", "value"),
        Input("id-switch-sort", "checked"),
        Input("id-hist-back", "value"),
        Input("id-matrix-hist", "value"),
    )
    def update_prognosis(
        _calc_store,
        file_props,
        m_size,
        sorted_flag,
        hist_back,
        matrix_hist,
    ):
        return handle_prognosis(
            file_props,
            m_size,
            sorted_flag,
            hist_back,
            matrix_hist,
            store,
            prognosis_cache,
            marker_store,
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
        Output("id-chances-collapse", "opened"),
        Output("id-but-toggle-graph", "children"),
        Output("id-but-toggle-chances", "children"),
        Output("id-splitter-col", "style"),
        Input("id-but-toggle-graph", "n_clicks"),
        Input("id-but-toggle-chances", "n_clicks"),
        State("id-graph-collapse", "opened"),
        State("id-chances-collapse", "opened"),
        prevent_initial_call=True,
    )
    def toggle_sections(graph_clicks, chances_clicks, graph_open, chances_open):
        if ctx.triggered_id == "id-but-toggle-graph":
            opened = handle_toggle_section(graph_clicks, graph_open, ctx.triggered_id)
            style = {"height": "calc(100vh - 140px)"} if opened else {"display": "none"}
            return opened, no_update, sectionChevron(opened), no_update, style
        opened = handle_toggle_section(chances_clicks, chances_open, ctx.triggered_id)
        return no_update, opened, no_update, sectionChevron(opened), no_update

    @app.callback(
        Output("id-prognosis-collapse", "opened"),
        Output("id-but-toggle-prognosis", "children"),
        Input("id-but-toggle-prognosis", "n_clicks"),
        State("id-prognosis-collapse", "opened"),
        prevent_initial_call=True,
    )
    def toggle_prognosis(n_clicks, is_open):
        opened = handle_toggle_section(n_clicks, is_open)
        return opened, sectionChevron(opened)

    @app.callback(
        Output("id-mr-collapse", "opened"),
        Output("id-but-toggle-mr", "children"),
        Output("id-but-view-foot-drawer", "children"),
        Input("id-but-toggle-mr", "n_clicks"),
        Input("id-but-view-foot-drawer", "n_clicks"),
        State("id-mr-collapse", "opened"),
        prevent_initial_call=True,
    )
    def toggle_foot_drawer(mr_clicks, header_clicks, is_open):
        opened = handle_toggle_drawer(mr_clicks or header_clicks, is_open)
        chevron = sectionChevron(opened)
        return opened, chevron, chevron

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
        Output("id-hints", "children"),
        Input("id-calc-store", "data"),
        State("id-file-props-store", "data"),
        State("id-order-select", "value"),
        State("id-hist-back", "value"),
        State("id-matrix-size", "value"),
    )
    def update_hints(
        calc_store,
        file_props,
        sel_order,
        hist_back,
        matrix_size,
    ):
        return handle_hints(
            calc_store,
            file_props,
            sel_order,
            hist_back,
            matrix_size,
            calc_cache,
            store,
            marker_store,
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
