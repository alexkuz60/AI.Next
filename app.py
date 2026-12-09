from __future__ import annotations

import sys

import dash_mantine_components as dmc
from dash import Dash
from dash_mantine_components import pre_render_color_scheme

import config
import libdatas as ld
import libgraphs as lg
import pipeline
from callbacks import _view_revision, register_callbacks
from layout import build_layout
from markers_store import MarkerStore, archive_digest
from state import (
    CalcCache,
    ChancesCache,
    FileEntry,
    FileStore,
    HistoryCache,
    PrognosisCache,
)


def create_app() -> Dash:
    """Create and configure the Dash application."""
    file_data, matrix_data, matrix_size, max_size, max_order, max_nums, track_num = (
        ld.uploadFileByName(
            str(config.DEFAULT_CSV),
            config.STARTUP_ORDER,
            config.STARTUP_MATRIX_SIZE,
            config.STARTUP_HIST_BACK,
            config.STARTUP_SORTED,
        )
    )

    store = FileStore()
    upload_id = store.put(
        FileEntry(
            filename=str(config.DEFAULT_CSV.relative_to(config.BASE_DIR)),
            data=file_data,
            nums=max_nums,
            orders=max_order,
        )
    )

    order_data = matrix_data[:, config.STARTUP_ORDER]
    marker_store = MarkerStore()
    core = pipeline.compute_core(
        order_data,
        matrix_size,
        max_nums,
        track_num,
        config.STARTUP_DEEP_MODE,
        marker_resolver=marker_store.resolve,
    )

    win_tracks = [
        ld.winnerTrack(file_data, config.STARTUP_HIST_BACK, o) for o in range(max_order)
    ]
    win_track = win_tracks[config.STARTUP_ORDER]
    other_win_tracks = [
        track
        for idx, track in enumerate(win_tracks)
        if idx != config.STARTUP_ORDER and track is not None
    ]

    repeated_track = (
        win_track
        if win_track is not None
        and order_data.size
        and int(order_data[0]) == win_track
        else None
    )
    if "pytest" not in sys.modules:
        marker_store.save_core(
            core,
            archive=str(config.DEFAULT_CSV.relative_to(config.BASE_DIR)),
            archive_hash=archive_digest(file_data),
            order_index=config.STARTUP_ORDER,
            hist_back=config.STARTUP_HIST_BACK,
            win_track=win_track,
            sorted_flag=config.STARTUP_SORTED,
            deep_mode=config.STARTUP_DEEP_MODE,
            orders=max_order,
            repeated_track=repeated_track,
        )

    calc_cache = CalcCache()
    calc_id = calc_cache.put(
        core,
        key=(
            upload_id,
            config.STARTUP_ORDER,
            config.STARTUP_HIST_BACK,
            matrix_size,
            config.STARTUP_DEEP_MODE,
            False,
            config.STARTUP_SORTED,
        ),
    )

    fig_matrix, fig_chances = pipeline.build_figures(
        core,
        [0.5, 0.5],
        config.STARTUP_DEEP,
        config.STARTUP_DEEP_MODE,
        win_track,
        other_win_tracks,
        _view_revision(
            {"upload_id": upload_id},
            config.STARTUP_ORDER,
            config.STARTUP_HIST_BACK,
            matrix_size,
            config.STARTUP_SORTED,
        ),
    )
    archive_name = str(config.DEFAULT_CSV.relative_to(config.BASE_DIR))
    prognosis_hist_to = config.STARTUP_HIST_BACK + config.STARTUP_MATRIX_HIST - 1
    prognosis_series = marker_store.load_prognosis(
        archive=archive_name,
        archive_hash=archive_digest(file_data),
        matrix_size=matrix_size,
        sorted_flag=config.STARTUP_SORTED,
        hist_from=config.STARTUP_HIST_BACK,
        hist_to=prognosis_hist_to,
    )
    if len(prognosis_series) < config.STARTUP_MATRIX_HIST * max_order:
        prognosis_series = pipeline.compute_prognosis_series(
            file_data, matrix_size, sorted_flag=config.STARTUP_SORTED
        )
        marker_store.save_prognosis(
            archive=archive_name,
            archive_hash=archive_digest(file_data),
            matrix_size=matrix_size,
            sorted_flag=config.STARTUP_SORTED,
            series=prognosis_series,
        )
        prognosis_series = prognosis_series[
            (prognosis_series["hist_back"] >= config.STARTUP_HIST_BACK)
            & (prognosis_series["hist_back"] <= prognosis_hist_to)
        ].reset_index(drop=True)
    fig_prognosis = lg.drawPrognosisChart(
        prognosis_series,
        config.STARTUP_HIST_BACK,
        max_order,
        config.STARTUP_HIST_BACK,
        prognosis_hist_to,
    )

    file_props = {
        "upload_id": upload_id,
        "filename": str(config.DEFAULT_CSV.relative_to(config.BASE_DIR)),
        "nums": max_nums,
        "orders": max_order,
        "deep_mode": config.STARTUP_DEEP_MODE,
        "deep": config.STARTUP_DEEP,
        "sorted": config.STARTUP_SORTED,
    }
    calc_store = {"calc_id": calc_id, "track_num": track_num}
    history_cache = HistoryCache()
    chances_cache = ChancesCache()
    prognosis_cache = PrognosisCache()

    app = Dash(
        __name__,
        external_stylesheets=dmc.styles.ALL,
        title="Prognosis Ai.Next",
        suppress_callback_exceptions=True,
    )

    app.layout = dmc.MantineProvider(
        [
            pre_render_color_scheme(),
            build_layout(
                file_props=file_props,
                calc_store=calc_store,
                fig_matrix=fig_matrix,
                fig_chances=fig_chances,
                fig_prognosis=fig_prognosis,
                mr_table=core.mr_table,
                filename=file_props["filename"],
                max_size=max_size,
                max_order=max_order,
                max_nums=max_nums,
                track_num=track_num,
                matrix_size=matrix_size,
                hist_back=config.STARTUP_HIST_BACK,
                order=config.STARTUP_ORDER,
                deep=config.STARTUP_DEEP,
                deep_mode=config.STARTUP_DEEP_MODE,
                sorted_flag=config.STARTUP_SORTED,
                calc_time=core.calc_time,
                matrix_hist=config.STARTUP_MATRIX_HIST,
                history_children=None,
                win_track=win_track,
                track_max_deep=core.track_max_deep,
            ),
        ],
        theme={"colorScheme": "dark"},
        forceColorScheme="dark",
    )

    register_callbacks(
        app,
        store,
        calc_cache,
        marker_store,
        history_cache,
        chances_cache,
        prognosis_cache,
    )
    return app
