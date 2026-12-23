from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace

import dash_mantine_components as dmc
import plotly.graph_objects as go
from dash import no_update

import blind
import config
import libgraphs as lg
import pipeline
from handlers import outputs
from layout import blindChips, blindNumbers, blindSeries, blindTracks
from state import LRUCache

DEEP_MODE = config.STARTUP_DEEP_MODE
BALANCE = [0.5, 0.5]

OPEN_OUTPUTS = (
    "store",
    "draft",
    "series_data",
    "series_value",
    "series_disabled",
    "track_data",
    "track_value",
    "chips",
    "excluded",
    "candidates",
    "candidates_disabled",
    "thin",
    "result",
    "error_text",
    "error_style",
    "save_disabled",
    "next_disabled",
    "progress",
)

CLICK_OUTPUTS = ("draft", "error_text", "error_style")
FIGURE_OUTPUTS = ("figure", "points")
COUNT_OUTPUTS = ("count", "candidates_data", "candidates_value")
SAVE_OUTPUTS = (
    "store",
    "result",
    "error_text",
    "error_style",
    "series_disabled",
    "chips",
    "candidates_disabled",
    "save_disabled",
    "next_disabled",
)

_CORE_CACHE = LRUCache(max_items=8)


def _empty_figure(title: str) -> go.Figure:
    fig = go.Figure(layout_template="plotly_dark")
    fig.update_layout(
        title=dict(text=title, x=0.01, y=0.97),
        height=460,
        margin=dict(t=50, l=10, r=10, b=10),
    )
    return fig


def _cells(draft: dict | None) -> list[list[int]]:
    """Anchor cells of the draft as ``[x, depth]`` pairs."""
    cells: list[list[int]] = []
    for cell in (draft or {}).get("cells") or ():
        try:
            cells.append([int(cell[0]), int(cell[1])])
        except (TypeError, ValueError, IndexError):
            continue
    return cells


def _numbers(values: Sequence[object] | None) -> tuple[int, ...]:
    return tuple(sorted({int(value) for value in values or ()}))


def _frame(store_data: dict | None) -> dict | None:
    """Frame row of the store, checked against the store checksum."""
    if not store_data or not store_data.get("frame_id"):
        return None
    conn = blind.connect()
    try:
        frame = blind.frame_by_id(conn, store_data["frame_id"])
    finally:
        conn.close()
    if frame is None or frame.get("checksum") != store_data.get("checksum"):
        return None
    return frame


def _core(
    frame: dict,
    series: int,
    off_tracks: tuple[int, ...],
    entry,
) -> pipeline.CoreResult:
    """Core of one frame, cached by frame, series and thinned tracks."""
    key = (
        frame["checksum"],
        int(frame["hist_back"]),
        int(frame["matrix_size"]),
        int(series),
        off_tracks,
    )
    cached = _CORE_CACHE.get(key)
    if cached is not None:
        return cached
    window = blind.frame_window(
        entry.data, frame["hist_back"], frame["matrix_size"], series
    )
    core = pipeline.compute_core(
        window,
        int(frame["matrix_size"]),
        int(entry.nums),
        0,
        DEEP_MODE,
        off_tracks=off_tracks,
    )
    return _CORE_CACHE.put(key, core)


def _points(cells: Sequence[Sequence[int]], core: pipeline.CoreResult, skip) -> object:
    """Read-out of the anchors: depth and the numbers that pass the cell."""
    if not cells:
        return dmc.Text("Опорные точки не заданы", size="xs", c="dimmed")
    rows = []
    for x, deep in cells:
        numbers = blind.passing_tracks(core.sum_tracks, x, deep, skip)
        text = (
            f"числа {', '.join(str(number) for number in numbers)}"
            if numbers
            else "нет активных чисел"
        )
        rows.append(dmc.Text(f"x={x}, глубина {deep}: {text}", size="xs"))
    return dmc.Stack(rows, gap=2)


def handle_open(
    file_props: dict | None,
    store_data: dict | None,
    series_value: str | None,
    track_value: str | None,
    entry,
    triggered_id: str | None,
) -> tuple:
    """Load the current hidden frame; a revealed frame stays until "next"."""
    if not file_props:
        return outputs(OPEN_OUTPUTS)

    checksum = file_props.get("checksum")
    if store_data and store_data.get("checksum") == checksum:
        if triggered_id != "id-but-blind-next":
            return outputs(OPEN_OUTPUTS)
        if not store_data.get("revealed"):
            return outputs(OPEN_OUTPUTS)

    nums = int(entry.nums) if entry is not None else int(file_props.get("nums") or 0)
    orders = int(entry.orders) if entry is not None else int(file_props.get("orders") or 1)
    series_data = blindSeries(orders)
    series = str(series_value) if str(series_value) in {
        item["value"] for item in series_data
    } else "0"
    track_data = blindTracks(nums)
    track = str(track_value) if str(track_value) in {
        item["value"] for item in track_data
    } else "1"

    values = {
        "store": {
            "checksum": checksum,
            "frame_id": None,
            "position": None,
            "total": 0,
            "saved": False,
            "revealed": False,
        },
        "draft": {"cells": [], "deep": 0},
        "series_data": series_data,
        "series_value": series,
        "series_disabled": False,
        "track_data": track_data,
        "track_value": track,
        "chips": blindChips(nums),
        "excluded": [],
        "candidates": [],
        "candidates_disabled": False,
        "thin": False,
        "result": "",
        "error_text": "",
        "error_style": {"display": "none"},
        "save_disabled": True,
        "next_disabled": True,
        "progress": "Кадр не выбран",
    }

    if entry is None:
        values["error_text"] = "Файл не загружен: выберите CSV в шапке"
        values["error_style"] = {"display": "block"}
        return outputs(OPEN_OUTPUTS, **values)

    matrix_size = config.STARTUP_MATRIX_SIZE
    try:
        conn = blind.connect()
        try:
            blind.ensure_plan(
                conn, checksum, file_props.get("filename"), entry.data.shape[0], matrix_size
            )
            frame = blind.current_frame(conn, checksum, matrix_size)
            _, total = blind.progress(conn, checksum, matrix_size)
        finally:
            conn.close()
    except ValueError as exc:
        values["error_text"] = str(exc)
        values["error_style"] = {"display": "block"}
        return outputs(OPEN_OUTPUTS, **values)

    values["store"] = {**values["store"], "total": total}
    if frame is None:
        values["progress"] = f"Все {total} кадров размечены"
        return outputs(OPEN_OUTPUTS, **values)

    values["store"] = {
        **values["store"],
        "frame_id": int(frame["id"]),
        "position": int(frame["position"]),
    }
    values["progress"] = f"Кадр {int(frame['position']) + 1} из {total}"
    values["save_disabled"] = False
    return outputs(OPEN_OUTPUTS, **values)


def handle_click(
    click_data: dict | None,
    series: str | None,
    store_data: dict | None,
    draft: dict | None,
    excluded: Sequence[str] | None,
    thin: bool | None,
    entry,
    triggered_id: str | None,
) -> tuple:
    """Depth from a plain click, anchor toggle from a ctrl+click."""
    if triggered_id == "id-blind-series":
        return outputs(CLICK_OUTPUTS, draft={"cells": [], "deep": 0})
    if not click_data or not click_data.get("points") or entry is None:
        return outputs(CLICK_OUTPUTS)

    point = click_data["points"][0]
    index_map = lg.trace_index_map(False)
    matrix_indexes = {index_map[uid] for uid in lg.matrix_trace_uids(False)}
    if int(point.get("curveNumber", -1)) not in matrix_indexes:
        return outputs(CLICK_OUTPUTS)

    try:
        frame = _frame(store_data)
        if frame is None:
            return outputs(CLICK_OUTPUTS)
        skip = _numbers(excluded)
        off_tracks = skip if thin else ()
        core = _core(frame, int(series or 0), off_tracks, entry)
    except Exception:
        return outputs(CLICK_OUTPUTS)

    cells = _cells(draft)
    deep = max(0, min(int((draft or {}).get("deep", 0)), len(core.levels_fft) - 1))
    limit = len(core.levels_fft) - 1

    if not click_data.get("ctrl"):
        value = int(point.get("y", 0))
        return outputs(
            CLICK_OUTPUTS, draft={"cells": cells, "deep": max(0, min(value, limit))}
        )

    if store_data.get("saved"):
        return outputs(
            CLICK_OUTPUTS,
            error_text="Кадр сохранён: опорные точки зафиксированы",
            error_style={"display": "block"},
        )
    try:
        cell = [int(round(float(point["x"]))), int(round(float(point["y"])))]
    except (KeyError, TypeError, ValueError):
        return outputs(CLICK_OUTPUTS)
    if not (0 <= cell[0] < core.matrix_size and 0 <= cell[1] <= limit):
        return outputs(CLICK_OUTPUTS)
    if cell in cells:
        return outputs(
            CLICK_OUTPUTS,
            draft={"cells": [item for item in cells if item != cell], "deep": deep},
            error_text="",
            error_style={"display": "none"},
        )
    if not blind.passing_tracks(core.sum_tracks, cell[0], cell[1], skip):
        return outputs(
            CLICK_OUTPUTS,
            error_text="В этой ячейке нет активных чисел",
            error_style={"display": "block"},
        )
    if len(cells) >= blind.MAX_ANCHORS:
        return outputs(
            CLICK_OUTPUTS,
            error_text=f"Опорных точек не больше {blind.MAX_ANCHORS}",
            error_style={"display": "block"},
        )
    return outputs(
        CLICK_OUTPUTS,
        draft={"cells": cells + [cell], "deep": deep},
        error_text="",
        error_style={"display": "none"},
    )


def handle_figure(
    store_data: dict | None,
    draft: dict | None,
    series: str | None,
    excluded: Sequence[str] | None,
    thin: bool | None,
    track: str | None,
    entry,
) -> tuple:
    """Figure of the hidden frame and the anchor read-out."""
    if not store_data or not store_data.get("frame_id") or entry is None:
        return _empty_figure("Кадр не выбран"), ""

    try:
        frame = _frame(store_data)
        if frame is None:
            return _empty_figure("Кадр не найден"), ""
        nums = int(entry.nums)
        skip = _numbers(excluded)
        off_tracks = skip if thin else ()
        if thin and len(off_tracks) >= nums:
            return _empty_figure("Все числа исключены"), ""
        chosen = store_data.get("series") if store_data.get("saved") else series
        core = _core(frame, int(chosen or 0), off_tracks, entry)
        deep = max(0, min(int((draft or {}).get("deep", 0)), len(core.levels_fft) - 1))
        track_num = max(0, min(int(track or 1) - 1, nums - 1))
        core = replace(core, track_num=track_num)
        cells = _cells(draft)
        figure = pipeline.build_figures(
            core,
            BALANCE,
            deep,
            DEEP_MODE,
            f"blind:{int(frame['id'])}:{int(chosen or 0)}:{int(bool(thin))}",
            cells,
        )
        return figure, _points(cells, core, skip)
    except Exception:
        return _empty_figure("Кадр не построен"), ""


def handle_count(
    excluded: Sequence[str] | None,
    candidates: Sequence[str] | None,
    file_props: dict | None,
) -> tuple:
    """Counter of excluded numbers and the candidate list of kept numbers."""
    nums = int((file_props or {}).get("nums") or 0)
    skip = _numbers(excluded)
    kept = max(0, nums - len(skip))
    text = (
        f"Исключено {len(skip)}, осталось {kept}; "
        f"нужно исключить не меньше {blind.min_excluded(nums)}"
    )
    data = [
        item for item in blindNumbers(nums) if int(item["value"]) not in skip
    ]
    chosen = [str(value) for value in candidates or ()]
    kept_chosen = [value for value in chosen if int(value) not in skip]
    value = kept_chosen if len(kept_chosen) != len(chosen) else no_update
    return text, data, value


def handle_save(
    n_clicks: int | None,
    store_data: dict | None,
    draft: dict | None,
    excluded: Sequence[str] | None,
    candidates: Sequence[str] | None,
    thin: bool | None,
    series: str | None,
    file_props: dict | None,
    entry,
) -> tuple:
    """Validate the draft, write it once and only then open the outcome."""
    if not n_clicks or not store_data or not store_data.get("frame_id") or entry is None:
        return outputs(SAVE_OUTPUTS)

    checksum = (file_props or {}).get("checksum")
    try:
        conn = blind.connect()
    except Exception:
        return outputs(
            SAVE_OUTPUTS,
            error_text="База разметки недоступна",
            error_style={"display": "block"},
        )

    try:
        frame = blind.frame_by_id(conn, store_data["frame_id"])
        if frame is None or frame.get("checksum") != checksum:
            return outputs(
                SAVE_OUTPUTS,
                error_text="Кадр не принадлежит текущему архиву",
                error_style={"display": "block"},
            )
        if not frame.get("saved_at"):
            cells = _cells(draft)
            picked = list(_numbers(excluded))
            chosen = list(_numbers(candidates))
            try:
                blind.validate(
                    cells, picked, chosen, int(entry.nums), int(frame["matrix_size"])
                )
                blind.save_frame(
                    conn, frame["id"], int(series or 0), cells, picked, chosen, thin
                )
            except ValueError as exc:
                return outputs(
                    SAVE_OUTPUTS,
                    error_text=str(exc),
                    error_style={"display": "block"},
                )
            frame = blind.frame_by_id(conn, frame["id"])
        winners = blind.reveal(conn, frame["id"], entry.data)
    finally:
        conn.close()

    skip = set(_numbers(json.loads(frame.get("excluded") or "[]")))
    chosen = list(_numbers(json.loads(frame.get("candidates") or "[]")))
    survived = [number for number in winners if number not in skip]
    lost = [number for number in winners if number in skip]
    hit = [number for number in chosen if number in set(winners)]
    lines = [
        f"H-back {int(frame['hist_back'])}: тираж {', '.join(str(n) for n in winners)}",
        f"Сохранено {len(survived)} из {len(winners)}",
        f"Исключены: {', '.join(str(n) for n in lost) if lost else 'нет'}",
        f"Осталось чисел: {int(entry.nums) - len(skip)}",
    ]
    if chosen:
        lines.append(
            f"Кандидаты: {', '.join(str(n) for n in chosen)}; "
            f"попадание: {', '.join(str(n) for n in hit) if hit else 'нет'}"
        )
    result = dmc.Stack([dmc.Text(line, size="xs") for line in lines], gap=2)
    return outputs(
        SAVE_OUTPUTS,
        store={
            **store_data,
            "saved": True,
            "revealed": True,
            "series": int(frame.get("series") or 0),
        },
        result=result,
        error_text="",
        error_style={"display": "none"},
        series_disabled=True,
        chips=blindChips(int(entry.nums), disabled=True),
        candidates_disabled=True,
        save_disabled=True,
        next_disabled=False,
    )
