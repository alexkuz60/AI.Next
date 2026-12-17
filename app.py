from __future__ import annotations

import dash_mantine_components as dmc
from dash import Dash
from dash_mantine_components import pre_render_color_scheme

import config
import libdatas as ld
import pipeline
import trajectory as tj
from callbacks import _view_revision, register_callbacks
from layout import build_layout
from state import CalcCache, FileEntry, FileStore

INDEX_TEMPLATE = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <link rel="preload" as="script" href="{{plotly_url}}">
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>"""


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
    core = pipeline.compute_core(
        order_data,
        matrix_size,
        max_nums,
        track_num,
        config.STARTUP_DEEP_MODE,
    )

    win_track = ld.winnerTrack(file_data, config.STARTUP_HIST_BACK, config.STARTUP_ORDER)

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

    fig_matrix = pipeline.build_figures(
        core,
        [0.5, 0.5],
        config.STARTUP_DEEP,
        config.STARTUP_DEEP_MODE,
        _view_revision(
            {"upload_id": upload_id},
            config.STARTUP_ORDER,
            config.STARTUP_HIST_BACK,
            matrix_size,
            config.STARTUP_SORTED,
        ),
    )

    file_props = {
        "upload_id": upload_id,
        "filename": str(config.DEFAULT_CSV.relative_to(config.BASE_DIR)),
        "checksum": tj.load_archive(config.DEFAULT_CSV).checksum,
        "nums": max_nums,
        "orders": max_order,
        "deep_mode": config.STARTUP_DEEP_MODE,
        "deep": config.STARTUP_DEEP,
        "sorted": config.STARTUP_SORTED,
    }
    calc_store = {"calc_id": calc_id, "track_num": track_num}

    app = Dash(
        __name__,
        external_stylesheets=dmc.styles.ALL,
        title="Prognosis Ai.Next",
        suppress_callback_exceptions=True,
    )
    app.index_string = INDEX_TEMPLATE.replace(
        "{{plotly_url}}",
        f"{app.config.requests_pathname_prefix}"
        "_dash-component-suites/plotly/package_data/plotly.min.js",
    )

    app.layout = dmc.MantineProvider(
        [
            pre_render_color_scheme(),
            build_layout(
                file_props=file_props,
                calc_store=calc_store,
                fig_matrix=fig_matrix,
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
                win_track=win_track,
            ),
        ],
        theme={"colorScheme": "dark"},
        forceColorScheme="dark",
    )

    register_callbacks(app, store, calc_cache)
    return app
