from __future__ import annotations

from collections.abc import Sequence

import dash_mantine_components as dmc
from dash import dcc, html
from dash_iconify import DashIconify

import blind
import config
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


def dataTable(
    rows: Sequence[dict],
    columns: Sequence[tuple[str, str]],
    cell_styles: dict[tuple[int, int], dict] | None = None,
    col_styles: dict[int, dict] | None = None,
) -> dmc.Table:
    """Compact table from a list of dicts and (key, title) columns.

    ``cell_styles`` maps ``(row, column)`` positions to inline styles and
    ``col_styles`` maps column positions to styles of their header and cells.
    """
    cell_styles = cell_styles or {}
    col_styles = col_styles or {}
    head = dmc.TableThead(
        dmc.TableTr(
            [
                dmc.TableTh(title, style=col_styles.get(index))
                for index, (_, title) in enumerate(columns)
            ]
        )
    )
    body = dmc.TableTbody(
        [
            dmc.TableTr(
                [
                    dmc.TableTd(
                        str(row.get(key, "")),
                        style=(
                            None
                            if not col_styles.get(index) and not cell_styles.get((r, index))
                            else {**col_styles.get(index, {}), **cell_styles.get((r, index), {})}
                        ),
                    )
                    for index, (key, _) in enumerate(columns)
                ]
            )
            for r, row in enumerate(rows)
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


def archiveTable(
    rows: Sequence[dict],
    columns: Sequence[tuple[str, str]],
    cell_styles: dict[tuple[int, int], dict] | None = None,
    col_styles: dict[int, dict] | None = None,
    max_height: int = 360,
) -> dmc.Table:
    """Archive cut-out table that scrolls inside its column."""
    table = dataTable(rows, columns, cell_styles, col_styles)
    return dmc.TableScrollContainer(
        table,
        type="native",
        minWidth="100%",
        mah=max_height,
    )


def placeholder(text: str) -> dmc.Text:
    return dmc.Text(text, size="xs", c="dimmed")


def blindChips(nums: int, disabled: bool = False) -> list[dmc.Chip]:
    """Number chips of the blind tab, locked once the frame is saved."""
    return [
        dmc.Chip(str(number), value=str(number), size="xs", disabled=disabled)
        for number in range(1, int(nums) + 1)
    ]


def blindNumbers(nums: int) -> list[dict]:
    """Number options of the blind tab: chips and candidates."""
    return [
        {"label": str(number), "value": str(number)}
        for number in range(1, int(nums) + 1)
    ]


def blindSeries(orders: int) -> list[dict]:
    """Series selector of the blind tab: the whole row or one order."""
    return [{"label": "Вся строка", "value": "0"}] + [
        {"label": f"Order {index}", "value": str(index)}
        for index in range(1, int(orders) + 1)
    ]


def blindTracks(nums: int) -> list[dict]:
    """Track selector of the blind tab, without winner trophies."""
    return [
        {"label": f"Track {number}", "value": str(number)}
        for number in range(1, int(nums) + 1)
    ]


def build_layout(
    *,
    file_props: dict,
    calc_store: dict,
    fig_matrix: object,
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
    win_track: int | None = None,
    group: bool = False,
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

    window_selector = dmc.Select(
        data=[{"label": f"W {value}", "value": str(value)} for value in config.WINDOW_CHOICES],
        value=str(config.STARTUP_WINDOW),
        size="xs",
        leftSection=DashIconify(icon="tabler:window-maximize"),
        w=100,
        allowDeselect=False,
        id="id-window-select",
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

    switch_group = dmc.Checkbox(
        size="xs",
        label="Group",
        checked=group,
        id="id-switch-group",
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

    but_wiki = dmc.Anchor(
        "Вики",
        id="id-but-wiki",
        href="/assets/wiki.html",
        target="_blank",
        anchorProps={"rel": "noopener"},
        **{"aria-label": "Открыть справочник XaosLab в новой вкладке"},
        size="sm",
        fw=700,
        px=10,
        py=4,
        style={
            "display": "inline-flex",
            "alignItems": "center",
            "borderRadius": "6px",
            "background": "#3b5bdb",
            "border": "1px solid rgba(255, 255, 255, 0.22)",
            "color": "#ffffff",
            "textDecoration": "none",
            "lineHeight": "1.1",
            "letterSpacing": "0.02em",
        },
    )

    app_header = dmc.AppShellHeader(
        [
            dcc.Store(id="id-file-props-store", data=file_props),
            dcc.Store(id="id-calc-store", data=calc_store),
            dcc.Store(id="id-cell-store", data={}),
            dcc.Store(id="id-matrix-click-store"),
            dcc.Store(id="id-facts-store", data={"open": False}),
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
                                    switch_group,
                                    order_selector,
                                    window_selector,
                                    history_back,
                                    scan_deep,
                                    matrix_size_input,
                                    track_selector,
                                    diff_mode_menu,
                                    switch_calc_matrix_f,
                                    but_recalc,
                                ]
                            ),
                        ],
                        span="auto",
                    ),
                    dmc.GridCol(
                        [dmc.Group([but_wiki], justify="flex-end")],
                        span="content",
                        offset=2,
                    ),
                ],
            ),
        ],
        mx=10,
    )

    error_alert = dmc.Alert(
        id="id-error",
        title="Ошибка",
        color="red",
        children="",
        style={"display": "none"},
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
                                    sectionHeader("Поле и матрица", "id-but-toggle-graph"),
                                    dmc.Collapse(
                                        dmc.Box(
                                            [
                                                dcc.Loading(
                                                    dcc.Graph(
                                                        figure=fig_matrix,
                                                        id="id-matrix",
                                                        style={
                                                            "height": "calc(100vh - 180px)"
                                                        },
                                                        config=GRAPH_CONFIG,
                                                    ),
                                                    type="circle",
                                                    delay_show=300,
                                                ),
                                                dmc.Stack(
                                                    [
                                                        dmc.Loader(size="md", type="dots"),
                                                        dmc.Text(
                                                            "Готовим матрицу…",
                                                            size="sm",
                                                            fw=500,
                                                        ),
                                                        dmc.Text(
                                                            "загрузка библиотек графика",
                                                            size="xs",
                                                            c="dimmed",
                                                            id="id-boot-stage",
                                                        ),
                                                    ],
                                                    id="id-boot-overlay",
                                                    align="center",
                                                    justify="center",
                                                    gap=6,
                                                ),
                                            ],
                                            id="id-matrix-shell",
                                            style={"position": "relative"},
                                        ),
                                        id="id-graph-collapse",
                                        opened=True,
                                    ),
                                ],
                                gap=2,
                            ),
                            span=49,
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
                            sectionHeader(
                                "Подсказки · Сценарии и решения · Архив",
                                "id-but-toggle-cards",
                            ),
                            dmc.Collapse(
                                dmc.Grid(
                                    [
                                        dmc.GridCol(
                                            dmc.Stack(
                                                [
                                                    dmc.Text("Подсказки", size="sm", fw=700),
                                                    dmc.Box(
                                                        placeholder(
                                                            "Подсказки появятся после пересчёта"
                                                        ),
                                                        id="id-hints",
                                                    ),
                                                ],
                                                gap=4,
                                            ),
                                            span=4,
                                        ),
                                        dmc.GridCol(
                                            dmc.Stack(
                                                [
                                                    dmc.Text(
                                                        "Сценарии и отмена", size="sm", fw=700
                                                    ),
                                                    dmc.Box(id="id-traj-scenarios"),
                                                    dmc.Text(
                                                        "Решение на кадре", size="sm", fw=700
                                                    ),
                                                    dmc.Box(id="id-traj-decision"),
                                                ],
                                                gap=4,
                                            ),
                                            span=4,
                                        ),
                                        dmc.GridCol(
                                            dmc.Stack(
                                                [
                                                    dmc.Text(
                                                        "Архив: H-back и M-size",
                                                        size="sm",
                                                        fw=700,
                                                    ),
                                                    dmc.Box(
                                                        placeholder(
                                                            "Вырезка появится после загрузки файла"
                                                        ),
                                                        id="id-traj-archive",
                                                    ),
                                                ],
                                                gap=4,
                                            ),
                                            span=4,
                                        ),
                                    ],
                                    gutter="sm",
                                ),
                                id="id-cards-collapse",
                                opened=True,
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
                dmc.Grid(
                    [
                        dmc.GridCol(
                            dcc.Loading(
                                dcc.Graph(id="id-traj-path", style={"height": "320px"}, config=GRAPH_CONFIG),
                                type="circle",
                            ),
                            span=6,
                        ),
                        dmc.GridCol(
                            dcc.Loading(
                                dcc.Graph(id="id-traj-joint", style={"height": "260px"}, config=GRAPH_CONFIG),
                                type="circle",
                            ),
                            span=6,
                        ),
                        dmc.GridCol(
                            dcc.Loading(
                                dcc.Graph(id="id-traj-comp", style={"height": "260px"}, config=GRAPH_CONFIG),
                                type="circle",
                            ),
                            span=6,
                        ),
                        dmc.GridCol(
                            dcc.Loading(
                                dcc.Graph(id="id-traj-peaks", style={"height": "260px"}, config=GRAPH_CONFIG),
                                type="circle",
                            ),
                            span=6,
                        ),
                    ],
                    gutter="sm",
                    ml=5,
                    mr=5,
                    mt="sm",
                ),
            ],
            gap="xs",
        ),
        value="trajectories",
    )

    history_panel = dmc.TabsPanel(
        dmc.Stack(
            [
                dmc.Group(
                    [
                        dmc.Select(
                            id="id-history-frame",
                            data=[],
                            value=None,
                            size="xs",
                            w=220,
                            placeholder="Кадр с решением",
                            allowDeselect=False,
                        ),
                        dmc.Button(
                            "Перейти к кадру",
                            id="id-but-history-goto",
                            size="compact-sm",
                            variant="light",
                            n_clicks=0,
                        ),
                        dmc.Button(
                            "Открыть факты h1..3",
                            id="id-but-history-facts",
                            size="compact-sm",
                            variant="light",
                            n_clicks=0,
                        ),
                    ],
                    gap="sm",
                ),
                dcc.Loading(
                    dmc.Box(id="id-history-content"),
                    type="circle",
                    delay_show=150,
                ),
            ],
            gap="sm",
            pt="sm",
            ml=5,
            mr=5,
        ),
        value="history",
    )

    wave_panel = dmc.TabsPanel(
        dmc.Stack(
            [
                dmc.Group(
                    [
                        dmc.NumberInput(
                            id="id-wave-freq",
                            value=0.125,
                            min=0.0,
                            max=0.5,
                            step=0.005,
                            prefix="f: ",
                            size="xs",
                            w=130,
                        ),
                        dmc.NumberInput(
                            id="id-wave-window",
                            value=32,
                            min=4,
                            max=240,
                            step=1,
                            prefix="L: ",
                            size="xs",
                            w=120,
                        ),
                        dmc.MultiSelect(
                            id="id-wave-off",
                            data=[{"label": f"Трек {i}", "value": str(i)} for i in range(1, 21)],
                            value=[],
                            size="xs",
                            w=260,
                            placeholder="Отключить треки",
                            clearable=True,
                            hidePickedOptions=True,
                            comboboxProps={"withinPortal": False},
                        ),
                        dmc.Button(
                            "Отключить и пересчитать",
                            id="id-but-wave-disable",
                            size="compact-sm",
                            variant="light",
                            n_clicks=0,
                        ),
                    ],
                    gap="sm",
                ),
                dmc.Grid(
                    [
                        dmc.GridCol(
                            dcc.Loading(
                                dcc.Graph(id="id-wave-sums", style={"height": "300px"}, config=GRAPH_CONFIG),
                                type="circle",
                            ),
                            span=6,
                        ),
                        dmc.GridCol(
                            dcc.Loading(
                                dcc.Graph(id="id-wave-phase", style={"height": "300px"}, config=GRAPH_CONFIG),
                                type="circle",
                            ),
                            span=6,
                        ),
                    ],
                    gutter="sm",
                ),
                dcc.Loading(
                    dcc.Graph(id="id-wave-disable", style={"height": "260px"}, config=GRAPH_CONFIG),
                    type="circle",
                ),
                dmc.Box(id="id-wave-card"),
            ],
            gap="sm",
            pt="sm",
            ml=5,
            mr=5,
        ),
        value="wave",
    )

    observer_panel = dmc.TabsPanel(
        dmc.Stack(
            [
                dmc.Group(
                    [
                        dmc.Select(
                            id="id-observer-horizon",
                            data=[{"label": f"h={value}", "value": str(value)} for value in (1, 2, 3)],
                            value="1",
                            size="xs",
                            w=110,
                            allowDeselect=False,
                        ),
                    ],
                    gap="sm",
                ),
                dcc.Loading(
                    dmc.Box(id="id-observer-content"),
                    type="circle",
                    delay_show=150,
                ),
            ],
            gap="sm",
            pt="sm",
            ml=5,
            mr=5,
        ),
        value="observer",
    )

    blind_panel = dmc.TabsPanel(
        dmc.Stack(
            [
                dcc.Store(id="id-blind-store", data={}),
                dcc.Store(id="id-blind-draft", data={"cells": [], "deep": 0}),
                dcc.Store(id="id-blind-click-store"),
                dmc.Group(
                    [
                        dmc.Text("Кадр не выбран", id="id-blind-progress", size="sm", fw=700),
                        dmc.Select(
                            id="id-blind-series",
                            data=blindSeries(max_order),
                            value="0",
                            size="xs",
                            w=140,
                            leftSection=DashIconify(icon="icon-park-solid:horizontal-tidy-up"),
                            allowDeselect=False,
                        ),
                        dmc.Select(
                            id="id-blind-track",
                            data=blindTracks(max_nums),
                            value="1",
                            size="xs",
                            w=130,
                            leftSection=DashIconify(icon="bi:bar-chart-steps"),
                            allowDeselect=False,
                        ),
                        dmc.Switch(
                            size="xs",
                            label="Прорежённая матрица",
                            labelPosition="left",
                            checked=False,
                            id="id-blind-thin",
                        ),
                        dmc.Button(
                            "Сохранить и открыть тираж",
                            id="id-but-blind-save",
                            size="compact-sm",
                            variant="light",
                            n_clicks=0,
                            disabled=True,
                        ),
                        dmc.Button(
                            "Следующий кадр",
                            id="id-but-blind-next",
                            size="compact-sm",
                            variant="light",
                            n_clicks=0,
                            disabled=True,
                        ),
                    ],
                    gap="sm",
                ),
                dmc.Text(
                    "Клик по матрице выбирает глубину волн, Ctrl+клик ставит или снимает "
                    "опорную точку. Номер кадра в архиве скрыт до сохранения.",
                    size="xs",
                    c="dimmed",
                ),
                dmc.Alert(
                    id="id-blind-error",
                    title="Ошибка",
                    color="red",
                    children="",
                    style={"display": "none"},
                ),
                dcc.Loading(
                    dcc.Graph(
                        id="id-blind-matrix",
                        style={"height": "calc(100vh - 330px)", "minHeight": "460px"},
                        config=GRAPH_CONFIG,
                    ),
                    type="circle",
                    delay_show=300,
                ),
                dmc.Box(id="id-blind-points"),
                dmc.Stack(
                    [
                        dmc.Text("Исключённые числа", size="sm", fw=700),
                        dmc.ChipGroup(
                            dmc.Group(
                                blindChips(max_nums), id="id-blind-chips", gap=6
                            ),
                            id="id-blind-excluded",
                            multiple=True,
                            value=[],
                        ),
                        dmc.Text(
                            f"Исключено 0, осталось {max_nums}; "
                            f"нужно исключить не меньше {blind.min_excluded(max_nums)}",
                            id="id-blind-count",
                            size="xs",
                            c="dimmed",
                        ),
                    ],
                    gap=4,
                ),
                dmc.MultiSelect(
                    id="id-blind-candidates",
                    data=blindNumbers(max_nums),
                    value=[],
                    maxValues=blind.MAX_CANDIDATES,
                    size="xs",
                    w=320,
                    label="Сильные кандидаты (до 3, необязательно)",
                    clearable=True,
                    hidePickedOptions=True,
                    comboboxProps={"withinPortal": False},
                ),
                dmc.Box(id="id-blind-result"),
            ],
            gap="sm",
            pt="sm",
            ml=5,
            mr=5,
        ),
        value="blind",
    )

    tabs = dmc.Tabs(
        [
            dmc.TabsList(
                [
                    dmc.TabsTab("Траектории", value="trajectories"),
                    dmc.TabsTab("История", value="history"),
                    dmc.TabsTab("Волна", value="wave"),
                    dmc.TabsTab("Наблюдатель", value="observer"),
                    dmc.TabsTab("Слепая разметка", value="blind"),
                ]
            ),
            matrix_panel,
            history_panel,
            wave_panel,
            observer_panel,
            blind_panel,
        ],
        value="trajectories",
        id="id-tabs",
        mt="xs",
    )

    app_main = dmc.AppShellMain([error_alert, tabs])

    return dmc.AppShell(
        [app_header, app_main],
        header={"height": 80},
    )
