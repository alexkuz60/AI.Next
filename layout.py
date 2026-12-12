from __future__ import annotations

from collections.abc import Sequence

import dash_mantine_components as dmc
import pandas as pd
from dash import dcc, html
from dash_iconify import DashIconify

import libdatas as ld

ICON_NAMES = [
    "streamline:wave-signal-solid",
    "material-symbols:airwave-rounded",
    "tabler:waves-electricity",
]

GRAPH_CONFIG = {
    "responsive": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "select2d",
        "lasso2d",
        "zoomIn2d",
        "zoomOut2d",
        "toggleSpikelines",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleHover",
        "toImage",
        "sendDataToCloud",
        "editInChartStudio",
        "logomark",
    ],
}


def mode_icon(mode: int) -> DashIconify:
    """Return a fresh icon component for a deep-shift mode."""
    return DashIconify(icon=ICON_NAMES[int(mode) % len(ICON_NAMES)])


def sectionChevron(opened: bool) -> DashIconify:
    """Chevron icon pointing down when the section is collapsed."""
    return DashIconify(
        icon="tabler:chevron-up" if opened else "tabler:chevron-down",
        width=18,
    )


def sectionHeader(title: str, button_id: str, opened: bool = True) -> dmc.Group:
    """Header of a collapsible workspace section with its toggle button."""
    return dmc.Group(
        [
            dmc.Text(title, fw="bolder", size="sm"),
            dmc.ActionIcon(
                sectionChevron(opened),
                id=button_id,
                variant="subtle",
                size="sm",
                n_clicks=0,
            ),
        ],
        justify="space-between",
        gap="xs",
        wrap="nowrap",
    )


def fileInfoCard(
    filename: str,
    arr_size: int,
    max_cols: int,
    max_num: int,
    calc_time: float,
) -> dmc.HoverCard:
    """Information card shown in the header."""
    return dmc.HoverCard(
        width=240,
        withArrow=True,
        position="bottom-start",
        offset=10,
        children=[
            dmc.HoverCardTarget(
                dcc.Upload(
                    dmc.ActionIcon(
                        DashIconify(icon="tabler:file-type-csv"), id="id-load-button"
                    ),
                    id="id-upload",
                ),
            ),
            dmc.HoverCardDropdown(
                [
                    dmc.List(
                        [
                            dmc.ListItem([dmc.Text(f"File name: {filename}")]),
                            dmc.ListItem([dmc.Text(f"Matrix max size: {arr_size}")]),
                            dmc.ListItem([dmc.Text(f"Orders: {max_cols}")]),
                            dmc.ListItem([dmc.Text(f"Max tracks: {max_num}")]),
                            dmc.ListItem(
                                [dmc.Text(f"Time calc: {calc_time:.3f} sec", c="red")],
                                icon=DashIconify(
                                    icon="mingcute:time-duration-fill", width=50
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


def _cellCount(value: object) -> int:
    """Number of marker hits stored in one table cell."""
    if isinstance(value, (list, tuple)):
        return len(value)
    return 0 if value == "" else 1


def mrTableData(
    df: pd.DataFrame,
    win_track: int | None = None,
    track_max_deep: Sequence[int] | None = None,
) -> list:
    """Build the markers table as dmc.Table children.

    Track numbers start at 1, matching the track selector.  The row of the
    winner track (``win_track``, 1-based) is highlighted.  ``track_max_deep``
    holds the maximum event depth of every track (0-based index).  The footer
    row sums the marker hits over all tracks.
    """
    head = dmc.TableThead(
        dmc.TableTr(
            [dmc.TableTh("track"), dmc.TableTh("max deep")]
            + [dmc.TableTh(str(column)) for column in df.columns]
        )
    )
    win_index = int(win_track) - 1 if win_track is not None else None
    rows = []
    for index, row in zip(df.index, df.values.tolist(), strict=True):
        depth = (
            ""
            if track_max_deep is None
            else str(int(track_max_deep[int(index)]))
        )
        cells = [str(int(index) + 1), depth] + [str(value) for value in row]
        if win_index is not None and int(index) == win_index:
            cells[0] = f"{ld.WIN_TRACK_ICON} {cells[0]}"
            rows.append(
                dmc.TableTr(
                    [
                        dmc.TableTd(cell, bg="violet.9", c="violet.1", fw=700)
                        for cell in cells
                    ]
                )
            )
        else:
            rows.append(dmc.TableTr([dmc.TableTd(cell) for cell in cells]))

    totals = [
        sum(_cellCount(value) for value in df[column].tolist())
        for column in df.columns
    ]
    foot = dmc.TableTfoot(
        dmc.TableTr(
            [
                dmc.TableTd(cell, fw=700)
                for cell in ["total", ""] + [str(total) for total in totals]
            ]
        )
    )
    return [head, dmc.TableTbody(rows), foot]


def historyTable(df: pd.DataFrame) -> dmc.Table:
    """Compact table of aggregated marker statistics."""
    head = dmc.TableThead(
        dmc.TableTr([dmc.TableTh(str(column)) for column in df.columns])
    )
    body = dmc.TableTbody(
        [
            dmc.TableTr([dmc.TableTd(str(value)) for value in row])
            for row in df.values.tolist()
        ]
    )
    return dmc.Table(
        [head, body],
        striped=True,
        highlightOnHover=True,
        withTableBorder=True,
        withColumnBorders=True,
        verticalSpacing=2,
        horizontalSpacing=4,
        fz=11,
    )


def kpiCard(label: str, value: str) -> dmc.Paper:
    """Small summary card for the history tab."""
    return dmc.Paper(
        [
            dmc.Text(label, size="xs", c="dimmed"),
            dmc.Text(value, size="lg", fw=700),
        ],
        p="sm",
        radius="md",
        withBorder=True,
    )


def format_duration(seconds: float) -> str:
    """Format a duration in seconds for the history KPI cards."""
    seconds = float(seconds or 0)
    if seconds < 60:
        return f"{seconds:.1f} с"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)} мин {rest:.0f} с"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours} ч {minutes} мин"


def historyContent(
    summary: dict,
    marker_df: pd.DataFrame,
    fig_fav: object,
    fig_depth: object,
    *,
    freq_df: pd.DataFrame | None = None,
    combo_df: pd.DataFrame | None = None,
    deep_df: pd.DataFrame | None = None,
    clusters_df: pd.DataFrame | None = None,
    forward_df: pd.DataFrame | None = None,
    dynamics_df: pd.DataFrame | None = None,
    fig_dynamics: object | None = None,
    runs_df: pd.DataFrame | None = None,
) -> list:
    """Build the history tab body: KPIs, charts, marker and check tables."""
    cards = dmc.SimpleGrid(
        cols=6,
        spacing="sm",
        children=[
            kpiCard("Матриц в базе", str(summary.get("matrices", 0))),
            kpiCard("Маркеров в словаре", str(summary.get("markers", 0))),
            kpiCard("Вхождений", str(summary.get("occurrences", 0))),
            kpiCard("Победителей размечено", str(summary.get("winners", 0))),
            kpiCard("Прогонов", str(summary.get("runs", 0))),
            kpiCard("Общее время", format_duration(summary.get("total_sec", 0))),
        ],
    )
    sections = [
        cards,
        dmc.Grid(
            [
                dmc.GridCol(
                    dcc.Loading(
                        dcc.Graph(figure=fig_fav, config=GRAPH_CONFIG),
                        type="circle",
                    ),
                    span=6,
                ),
                dmc.GridCol(
                    dcc.Loading(
                        dcc.Graph(figure=fig_depth, config=GRAPH_CONFIG),
                        type="circle",
                    ),
                    span=6,
                ),
            ],
            gutter="sm",
        ),
    ]
    if fig_dynamics is not None:
        sections.append(
            dcc.Loading(
                dcc.Graph(figure=fig_dynamics, config=GRAPH_CONFIG),
                type="circle",
            )
        )
    items = [
        dmc.AccordionItem(
            [
                dmc.AccordionControl("Маркеры и благоприятность"),
                dmc.AccordionPanel(
                    dmc.Box(historyTable(marker_df), style={"overflowX": "auto"})
                ),
            ],
            value="markers",
        )
    ]
    for title, table in (
        ("Победители по признаку частотности", freq_df),
        ("Комбинации частотностей по ордерам", combo_df),
        ("Глубины события лучшего маркера", deep_df),
        ("Кластеры благоприятности", clusters_df),
        ("Чтение вперёд: hit-rate и отрыв", forward_df),
        ("Динамика: multi-scale", dynamics_df),
        ("Прогоны и время", runs_df),
    ):
        if table is None or table.empty:
            continue
        items.append(
            dmc.AccordionItem(
                [
                    dmc.AccordionControl(title),
                    dmc.AccordionPanel(
                        dmc.Box(historyTable(table), style={"overflowX": "auto"})
                    ),
                ],
                value=title,
            )
        )
    sections.append(
        dmc.Accordion(
            items,
            multiple=True,
            value=[item.value for item in items],
            variant="separated",
            chevronPosition="left",
        )
    )
    return sections


def build_layout(
    *,
    file_props: dict,
    calc_store: dict,
    fig_matrix: object,
    fig_chances: object,
    fig_prognosis: object,
    mr_table: pd.DataFrame,
    filename: str,
    max_size: int,
    max_order: int,
    max_nums: int,
    track_num: int,
    matrix_size: int,
    hist_back: int,
    order: int,
    deep: int,
    deep_mode: int,
    sorted_flag: bool,
    calc_time: float,
    matrix_hist: int = 100,
    history_children: list | None = None,
    win_track: int | None = None,
    track_max_deep: Sequence[int] | None = None,
) -> dmc.AppShell:
    """Build the full application layout."""
    order_selector = dmc.Select(
        data=[{"label": f"Order {i + 1}", "value": str(i + 1)} for i in range(max_order)],
        value=str(order + 1),
        size="xs",
        leftSection=DashIconify(icon="icon-park-solid:horizontal-tidy-up"),
        w=100,
        allowDeselect=False,
        id="id-order-select",
    )

    switch_sort = dmc.Switch(
        size="xs",
        onLabel=DashIconify(icon="tabler:sort-0-9", width=20),
        radius="md",
        label="Sorted",
        labelPosition="left",
        checked=sorted_flag,
        id="id-switch-sort",
    )

    matrix_size_input = dmc.NumberInput(
        value=matrix_size,
        min=2,
        max=max_size,
        prefix="M-size: ",
        leftSection=DashIconify(icon="healthicons:ui-menu-grid"),
        w=150,
        size="xs",
        id="id-matrix-size",
    )

    history_back = dmc.NumberInput(
        id="id-hist-back",
        min=0,
        max=max_size,
        value=hist_back,
        prefix="H-back: ",
        leftSection=DashIconify(icon="ph:arrow-fat-lines-right-bold"),
        w=120,
        size="xs",
    )

    matrix_hist_input = dmc.NumberInput(
        id="id-matrix-hist",
        min=1,
        max=max_size,
        value=matrix_hist,
        prefix="M-hist: ",
        leftSection=DashIconify(icon="tabler:history"),
        w=130,
        size="xs",
    )

    but_collect = dmc.ActionIcon(
        DashIconify(icon="tabler:database-plus"),
        color="blue",
        variant="filled",
        n_clicks=0,
        id="id-but-collect",
    )

    but_clear_db = dmc.ActionIcon(
        DashIconify(icon="tabler:trash"),
        color="red",
        variant="light",
        n_clicks=0,
        id="id-but-clear-db",
    )

    scan_deep = dmc.NumberInput(
        id="id-markov-deep",
        min=0,
        value=deep,
        prefix="M-deep: ",
        leftSection=DashIconify(icon="gravity-ui:list-timeline"),
        w=120,
        size="xs",
    )

    switch_calc_matrix_f = dmc.Switch(
        size="xs",
        onLabel=DashIconify(icon="fa6-solid:left-right", width=20),
        radius="md",
        label="Calc Matrix-F",
        labelPosition="left",
        checked=False,
        id="id-switch-calc-matrix-f",
    )

    track_selector = dmc.Select(
        data=ld.setTrackList(track_num, max_nums, hist_back, win_track),
        value=str(track_num + 1),
        size="xs",
        w=130,
        leftSection=DashIconify(icon="bi:bar-chart-steps"),
        allowDeselect=False,
        id="id-track-select",
    )

    diff_mode_menu = dmc.Menu(
        children=[
            dmc.MenuTarget(
                dmc.ActionIcon(mode_icon(deep_mode), id="id-but-diff-mode"),
                boxWrapperProps="children",
            ),
            dmc.MenuDropdown(
                [
                    dmc.MenuLabel("Deep shift mode:"),
                    dmc.MenuDivider(),
                    dmc.MenuItem(
                        "Stazis",
                        id="id-mode-stazis",
                        leftSection=mode_icon(0),
                    ),
                    dmc.MenuItem(
                        "Deep Y",
                        id="id-mode-deep",
                        leftSection=mode_icon(1),
                    ),
                    dmc.MenuItem(
                        "Smart mode",
                        id="id-mode-smart",
                        leftSection=mode_icon(2),
                        color="yellow",
                    ),
                ]
            ),
        ],
        id="id-diff-mode",
        trigger="hover",
        withArrow=True,
    )

    but_recalc = dmc.ActionIcon(
        DashIconify(icon="fluent:calculator-arrow-clockwise-20-regular"),
        color="green",
        variant="filled",
        n_clicks=0,
        id="id-but-recalc",
    )

    but_reset_off = dmc.ActionIcon(
        DashIconify(icon="tabler:filter-off"),
        color="yellow",
        variant="light",
        n_clicks=0,
        id="id-but-reset-off",
    )

    but_view_3d = dmc.ActionIcon(
        DashIconify(icon="mage:box-3d-scan"),
        color="green",
        variant="filled",
        n_clicks=0,
        id="id-but-view-3d",
    )

    but_view_foot_drawer = dmc.ActionIcon(
        DashIconify(icon="majesticons:table-line"),
        n_clicks=0,
        id="id-but-view-foot-drawer",
    )

    app_header = dmc.AppShellHeader(
        [
            dcc.Store(id="id-file-props-store", data=file_props),
            dcc.Store(id="id-calc-store", data=calc_store),
            dcc.Store(id="id-cell-store", data={}),
            dcc.Store(id="id-matrix-click-store"),
            dcc.Store(id="id-chances-click-store"),
            dcc.Store(
                id="id-chances-gate-store",
                data={"gate": None, "dim": False, "off": []},
            ),
            html.Div(id="id-layer-apply", style={"display": "none"}),
            html.Div(id="id-layer-save", style={"display": "none"}),
            dcc.Store(id="id-viewport", data={"h": 900}),
            dmc.Grid(
                [
                    dmc.GridCol(
                        [
                            dmc.Group(
                                [
                                    dmc.Text(
                                        "XaosLab",
                                        size="xl",
                                        fw="bolder",
                                        variant="gradient",
                                        gradient={"from": "indigo", "to": "yellow", "deg": 45},
                                    ),
                                    dmc.Box(
                                        [
                                            fileInfoCard(
                                                filename,
                                                max_size,
                                                max_order,
                                                max_nums,
                                                calc_time,
                                            )
                                        ],
                                        id="id-info-card",
                                    ),
                                    switch_sort,
                                    order_selector,
                                    history_back,
                                    scan_deep,
                                    matrix_size_input,
                                    matrix_hist_input,
                                    but_collect,
                                    but_clear_db,
                                    track_selector,
                                    diff_mode_menu,
                                    switch_calc_matrix_f,
                                    but_recalc,
                                    but_reset_off,
                                ]
                            ),
                        ],
                        span="auto",
                    ),
                    dmc.GridCol(
                        [dmc.Group([but_view_foot_drawer, but_view_3d], justify="flex-end")],
                        span="content",
                        offset=2,
                    ),
                ],
            ),
        ],
        mx=10,
    )

    mr_table_component = dmc.Table(
        id="id-mr-table",
        striped=True,
        highlightOnHover=True,
        withTableBorder=True,
        withColumnBorders=True,
        children=mrTableData(mr_table, win_track, track_max_deep),
        verticalSpacing=1,
        horizontalSpacing=2,
        fz=10,
    )

    error_alert = dmc.Alert(
        id="id-error",
        title="Ошибка",
        color="red",
        children="",
        style={"display": "none"},
    )

    modal_3d = dmc.Modal(
        id="id-3d-modal",
        title="3D Surface",
        size="100%",
        opened=False,
        children=[
            dcc.Graph(id="id-3d-graph", style={"height": "70vh"}),
            dmc.Group(
                [dmc.Button("Закрыть", id="id-3d-close", variant="light")],
                justify="flex-end",
                mt="sm",
            ),
        ],
    )

    modal_clear_db = dmc.Modal(
        id="id-clear-db-modal",
        title="Очистить базу?",
        opened=False,
        children=[
            dmc.Text(
                "Все матрицы, маркеры и прогоны будут удалены безвозвратно.",
                size="sm",
            ),
            dmc.Group(
                [
                    dmc.Button("Отмена", id="id-but-clear-cancel", variant="light"),
                    dmc.Button("Очистить", id="id-but-clear-confirm", color="red"),
                ],
                justify="flex-end",
                mt="md",
            ),
        ],
    )

    matrix_panel = dmc.TabsPanel(
        dmc.Stack(
            [
                dmc.Grid(
                    [
                        dmc.GridCol(
                            dmc.Stack(
                                [
                                    dmc.Box(
                                        id="id-splitter",
                                        className="splitter-handle",
                                        **{"aria-label": "Изменить высоту рядов"},
                                    ),
                                    dmc.Stack(
                                        [
                                            dmc.Button(
                                                "50",
                                                id="id-preset-50",
                                                size="compact-xs",
                                                variant="subtle",
                                                px=2,
                                                n_clicks=0,
                                            ),
                                            dmc.Button(
                                                "65",
                                                id="id-preset-65",
                                                size="compact-xs",
                                                variant="subtle",
                                                px=2,
                                                n_clicks=0,
                                            ),
                                            dmc.Button(
                                                "35",
                                                id="id-preset-35",
                                                size="compact-xs",
                                                variant="subtle",
                                                px=2,
                                                n_clicks=0,
                                            ),
                                        ],
                                        gap=2,
                                    ),
                                    dmc.Box(
                                        dcc.Slider(
                                            id="id-slider-balance",
                                            min=0.1,
                                            step=0.05,
                                            value=0.5,
                                            max=1.0,
                                            vertical=True,
                                            verticalHeight=900,
                                            updatemode="mouseup",
                                            persistence=True,
                                        ),
                                        style={"display": "none"},
                                    ),
                                ],
                                gap=4,
                                align="center",
                                id="id-splitter-col",
                                style={"height": "calc(100vh - 140px)"},
                            ),
                            span=1,
                            mt=0,
                        ),
                        dmc.GridCol(
                            dmc.Stack(
                                [
                                    sectionHeader(
                                        "Waves & Matrix", "id-but-toggle-graph"
                                    ),
                                    dmc.Collapse(
                                        dcc.Loading(
                                            dcc.Graph(
                                                figure=fig_matrix,
                                                id="id-matrix",
                                                style={"height": "calc(100vh - 180px)"},
                                                config=GRAPH_CONFIG,
                                            ),
                                            type="circle",
                                            delay_show=300,
                                        ),
                                        id="id-graph-collapse",
                                        opened=True,
                                    ),
                                    dmc.Stack(
                                        [
                                            sectionHeader(
                                                "Prognosis Analysis",
                                                "id-but-toggle-prognosis",
                                            ),
                                            dmc.Collapse(
                                                dmc.Stack(
                                                    [
                                                        dcc.Loading(
                                                            dcc.Graph(
                                                                figure=fig_prognosis,
                                                                id="id-prognosis",
                                                                style={
                                                                    "height": "340px"
                                                                },
                                                                config=GRAPH_CONFIG,
                                                            ),
                                                            type="circle",
                                                            delay_show=300,
                                                        ),
                                                    ],
                                                    gap="xs",
                                                ),
                                                id="id-prognosis-collapse",
                                                opened=True,
                                            ),
                                        ],
                                        gap=2,
                                    ),
                                ],
                                gap=2,
                            ),
                            span=44,
                        ),
                        dmc.GridCol(
                            dmc.Stack(
                                [
                                    sectionHeader("Next", "id-but-toggle-chances"),
                                    dmc.Collapse(
                                        dmc.Stack(
                                            [
                                                dmc.Group(
                                                    [
                                                        dmc.Checkbox(
                                                            id="id-chances-all-orders",
                                                            label="All orders",
                                                            size="xs",
                                                            checked=False,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        dmc.Switch(
                                                            id="id-chances-bands",
                                                            label="Полосы",
                                                            size="xs",
                                                            checked=True,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                    ],
                                                    justify="space-between",
                                                    gap="xs",
                                                    wrap="nowrap",
                                                ),
                                                dmc.MultiSelect(
                                                    id="id-chances-methods",
                                                    data=ld.chancesMethodsData(False),
                                                    value=[ld.CHANCE_METHOD_TEST],
                                                    size="xs",
                                                    w="100%",
                                                    clearable=False,
                                                    hidePickedOptions=True,
                                                    persistence=True,
                                                    persistence_type="local",
                                                    comboboxProps={"withinPortal": False},
                                                ),
                                                dcc.Loading(
                                                    dcc.Graph(
                                                        figure=fig_chances,
                                                        id="id-chances",
                                                    ),
                                                    type="circle",
                                                ),
                                            ],
                                            align="stretch",
                                            gap="5",
                                        ),
                                        id="id-chances-collapse",
                                        opened=True,
                                    ),
                                ],
                                gap=2,
                            ),
                            span=5,
                        ),
                    ],
                    columns=50,
                    overflow="scroll",
                    gutter=5,
                    ml=5,
                    mt=8,
                ),
                dmc.Paper(
                    dmc.Stack(
                        [
                            dmc.Text("Подсказки", size="sm", fw=700),
                            dmc.Box(
                                dmc.Text(
                                    "Подсказки появятся после пересчёта",
                                    size="xs",
                                    c="dimmed",
                                ),
                                id="id-hints",
                            ),
                        ],
                        gap=4,
                    ),
                    p="sm",
                    ml=5,
                    mr=5,
                    mt="sm",
                    withBorder=True,
                    radius="md",
                ),
                dmc.Stack(
                    [
                        sectionHeader(
                            "Relations Markers", "id-but-toggle-mr", opened=False
                        ),
                        dmc.Collapse(
                            mr_table_component,
                            id="id-mr-collapse",
                            opened=False,
                        ),
                    ],
                    gap=2,
                    ml=5,
                    mb="sm",
                ),
            ],
            gap="xs",
        ),
        value="matrix",
    )

    history_controls = dmc.Group(
        [
            dmc.Select(
                id="id-history-order",
                data=[{"label": "All orders", "value": "all"}]
                + [
                    {"label": f"Order {i + 1}", "value": str(i + 1)}
                    for i in range(max_order)
                ],
                value="all",
                size="xs",
                w=140,
                allowDeselect=False,
            ),
            dmc.NumberInput(
                id="id-history-min",
                min=1,
                max=1000,
                value=10,
                prefix="Min matrices: ",
                w=170,
                size="xs",
            ),
            dmc.ActionIcon(
                DashIconify(icon="tabler:refresh"),
                n_clicks=0,
                id="id-but-history-refresh",
                variant="light",
            ),
        ],
        gap="sm",
    )

    history_placeholder = dmc.Stack(
        [
            dmc.Skeleton(height=64, radius="md"),
            dmc.Text(
                "Таблицы истории считаются при открытии вкладки History.",
                size="sm",
                c="dimmed",
            ),
        ],
        gap="sm",
    )

    history_panel = dmc.TabsPanel(
        dcc.Loading(
            dmc.Stack(
                [
                    history_controls,
                    dmc.Box(
                        history_children
                        if history_children is not None
                        else history_placeholder,
                        id="id-history-content",
                    ),
                ],
                gap="sm",
                pt="sm",
            ),
            type="circle",
            delay_show=150,
            overlay_style={
                "background": "rgba(20,21,23,0.55)",
                "backdropFilter": "blur(1px)",
                "zIndex": 10,
            },
        ),
        value="history",
    )

    tabs = dmc.Tabs(
        [
            dmc.TabsList(
                [
                    dmc.TabsTab("Matrix", value="matrix"),
                    dmc.TabsTab("History", value="history"),
                ]
            ),
            matrix_panel,
            history_panel,
        ],
        value="matrix",
        id="id-tabs",
        mt="xs",
    )

    app_main = dmc.AppShellMain([error_alert, tabs, modal_3d, modal_clear_db])

    return dmc.AppShell(
        [app_header, app_main],
        header={"height": 80},
    )
