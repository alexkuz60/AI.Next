from __future__ import annotations

import json
import random

import numpy as np
import plotly.graph_objects as go
import pytest
from dash import no_update
from dash.development.base_component import Component

import blind
import blind_ui
import config
from state import FileEntry

ROWS = 7001
SIZE = 240
NUMS = 20
ORDERS = 4


@pytest.fixture()
def blind_db(tmp_path, monkeypatch):
    path = tmp_path / "blind.db"
    monkeypatch.setattr(config, "BLIND_DB", path)
    return path


@pytest.fixture()
def entry(csv_4x20) -> FileEntry:
    return FileEntry(
        filename="csv_data/4x20.csv", data=csv_4x20, nums=NUMS, orders=ORDERS
    )


def _props(checksum: str = "sum-1") -> dict:
    return {
        "upload_id": "upload-1",
        "filename": "csv_data/4x20.csv",
        "checksum": checksum,
        "nums": NUMS,
        "orders": ORDERS,
    }


def _open(props, entry, store=None, series=None, track=None, triggered=None) -> dict:
    result = blind_ui.handle_open(props, store, series, track, entry, triggered)
    return dict(zip(blind_ui.OPEN_OUTPUTS, result, strict=True))


def _save(
    props,
    entry,
    store,
    draft,
    excluded,
    candidates=(),
    thin=False,
    series="0",
    n_clicks=1,
) -> dict:
    result = blind_ui.handle_save(
        n_clicks, store, draft, excluded, candidates, thin, series, props, entry
    )
    return dict(zip(blind_ui.SAVE_OUTPUTS, result, strict=True))


def _payload(value):
    if isinstance(value, go.Figure):
        return value.to_plotly_json()
    if isinstance(value, Component):
        return value.to_plotly_json()
    return value


def _dump(values: dict) -> str:
    return json.dumps(
        {key: _payload(value) for key, value in values.items()},
        default=lambda value: (
            value.to_plotly_json() if isinstance(value, Component) else str(value)
        ),
    )


def test_plan_frames_order_is_shuffled() -> None:
    plan = blind.plan_frames(ROWS, SIZE, random.Random(7))
    assert plan != sorted(plan)
    assert plan != sorted(plan, reverse=True)


def test_plan_frames_count_and_range() -> None:
    plan = blind.plan_frames(ROWS, SIZE, random.Random(7))
    assert len(plan) == 29
    assert len(set(plan)) == 29
    for hist_back in plan:
        assert hist_back >= 1
        assert hist_back + SIZE - 1 <= ROWS - 1


def test_plan_keeps_outcomes_out_of_windows() -> None:
    plan = blind.plan_frames(ROWS, SIZE, random.Random(11))
    windows: set[int] = set()
    for hist_back in plan:
        windows.update(range(hist_back, hist_back + SIZE))
    outcomes = {hist_back - 1 for hist_back in plan}
    assert not (windows & outcomes)


def test_plan_rejects_short_archive() -> None:
    with pytest.raises(ValueError, match="строк"):
        blind.plan_frames(SIZE, SIZE, random.Random(1))


def test_ensure_plan_is_one_time(blind_db) -> None:
    conn = blind.connect()
    try:
        total = blind.ensure_plan(conn, "sum-1", "a.csv", ROWS, SIZE)
        first = [row["hist_back"] for row in conn.execute("SELECT * FROM blind_frames")]
        again = blind.ensure_plan(conn, "sum-1", "a.csv", ROWS, SIZE)
        second = [row["hist_back"] for row in conn.execute("SELECT * FROM blind_frames")]
        assert total == again == 29
        assert first == second
        assert blind.progress(conn, "sum-1", SIZE) == (0, 29)
    finally:
        conn.close()


def test_save_frame_is_immutable(blind_db) -> None:
    conn = blind.connect()
    try:
        blind.ensure_plan(conn, "sum-1", "a.csv", ROWS, SIZE)
        frame = blind.current_frame(conn, "sum-1", SIZE)
        blind.save_frame(conn, frame["id"], 0, [[1, 0], [2, 1]], [1, 2, 3], [4], False)
        with pytest.raises(ValueError, match="сохранён"):
            blind.save_frame(conn, frame["id"], 1, [[5, 0], [6, 1]], [4, 5, 6], [], True)
        stored = blind.frame_by_id(conn, frame["id"])
        assert stored["series"] == 0
        assert json.loads(stored["anchors"]) == [[1, 0], [2, 1]]
        assert json.loads(stored["excluded"]) == [1, 2, 3]
        assert blind.progress(conn, "sum-1", SIZE) == (1, 29)
    finally:
        conn.close()


def test_reveal_before_save_raises(blind_db, entry) -> None:
    conn = blind.connect()
    try:
        blind.ensure_plan(conn, "sum-1", "a.csv", ROWS, SIZE)
        frame = blind.current_frame(conn, "sum-1", SIZE)
        with pytest.raises(ValueError, match="сохраните"):
            blind.reveal(conn, frame["id"], entry.data)
    finally:
        conn.close()


def test_validate_rules() -> None:
    anchors = [[1, 0], [2, 1]]
    excluded = list(range(1, 12))
    blind.validate(anchors, excluded, [13], NUMS, SIZE)

    with pytest.raises(ValueError, match="опорных точек"):
        blind.validate([[1, 0]], excluded, [], NUMS, SIZE)
    with pytest.raises(ValueError, match="повторяться"):
        blind.validate([[1, 0], [1, 0]], excluded, [], NUMS, SIZE)
    with pytest.raises(ValueError, match="вне матрицы"):
        blind.validate([[SIZE, 0], [1, 1]], excluded, [], NUMS, SIZE)
    with pytest.raises(ValueError, match="не меньше 11"):
        blind.validate(anchors, list(range(1, 11)), [], NUMS, SIZE)
    with pytest.raises(ValueError, match="все числа"):
        blind.validate(anchors, list(range(1, NUMS + 1)), [], NUMS, SIZE)
    with pytest.raises(ValueError, match="Кандидатов"):
        blind.validate(anchors, excluded, [12, 13, 14, 15], NUMS, SIZE)
    with pytest.raises(ValueError, match="исключено"):
        blind.validate(anchors, excluded, [1], NUMS, SIZE)
    assert blind.min_excluded(NUMS) == 11
    assert blind.min_excluded(30) == 16
    assert blind.min_excluded(10) == 6


def test_passing_tracks() -> None:
    sum_tracks = np.array([[1, 2, 1], [2, 2, 3]], dtype=np.int32)
    assert blind.passing_tracks(sum_tracks, 0, 1) == [1, 3]
    assert blind.passing_tracks(sum_tracks, 0, 1, [3]) == [1]
    assert blind.passing_tracks(sum_tracks, 1, 2) == [1, 2]
    assert blind.passing_tracks(sum_tracks, 1, 5) == []


def test_frame_window_row_and_order(entry) -> None:
    row = blind.frame_window(entry.data, 241, SIZE, 0)
    column = blind.frame_window(entry.data, 241, SIZE, 2)
    assert row.shape == (SIZE, ORDERS)
    assert column.shape == (SIZE,)
    assert np.array_equal(column, entry.data[241 : 241 + SIZE, 1])


def test_handlers_do_not_leak_before_save(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    assert opened["progress"] == "Кадр 1 из 29"
    assert opened["save_disabled"] is False

    conn = blind.connect()
    try:
        first = blind.frame_by_id(conn, opened["store"]["frame_id"])
        blind.save_frame(conn, first["id"], 0, [[1, 0], [2, 1]], list(range(1, 12)), [], False)
        blind.reveal(conn, first["id"], entry.data)
    finally:
        conn.close()

    revealed = {**opened["store"], "saved": True, "revealed": True}
    opened = _open(props, entry, revealed, None, None, "id-but-blind-next")
    store = opened["store"]
    conn = blind.connect()
    try:
        frame = blind.frame_by_id(conn, store["frame_id"])
    finally:
        conn.close()
    assert frame["hist_back"] > SIZE
    assert set(store) == {"checksum", "frame_id", "position", "total", "saved", "revealed"}

    figure, points = blind_ui.handle_figure(
        store, opened["draft"], opened["series_value"], [], False, "1", entry
    )
    count = blind_ui.handle_count([], [], props)
    values = {
        **opened,
        "figure": figure,
        "points": points,
        "count": count[0],
        "candidates_data": count[1],
    }
    payload = _dump(values)
    assert "hist_back" not in payload
    assert "winners" not in payload
    assert str(frame["hist_back"]) not in payload
    assert str(frame["hist_back"] - 1) not in payload


def test_save_then_reveal_row(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    store = opened["store"]
    excluded = [str(number) for number in range(1, 12)]
    saved = _save(
        props,
        entry,
        store,
        {"cells": [[3, 0], [4, 1]], "deep": 1},
        excluded,
        ["13"],
    )
    assert saved["error_text"] == ""
    assert saved["store"]["saved"] is True
    assert saved["next_disabled"] is False

    conn = blind.connect()
    try:
        frame = blind.frame_by_id(conn, store["frame_id"])
        winners = blind.reveal(conn, frame["id"], entry.data)
    finally:
        conn.close()
    expected = [int(value) for value in entry.data[frame["hist_back"] - 1]]
    assert winners == expected
    text = _dump({"result": saved["result"]})
    assert f"H-back {frame['hist_back']}" in text
    for number in expected:
        assert str(number) in text


def test_save_then_reveal_order(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry, series="2")
    store = opened["store"]
    saved = _save(
        props,
        entry,
        store,
        {"cells": [[3, 0], [4, 1]], "deep": 0},
        [str(number) for number in range(1, 12)],
        series="2",
    )
    assert saved["error_text"] == ""
    conn = blind.connect()
    try:
        frame = blind.frame_by_id(conn, store["frame_id"])
        winners = blind.reveal(conn, frame["id"], entry.data)
    finally:
        conn.close()
    assert winners == [int(entry.data[frame["hist_back"] - 1, 1])]


def test_double_save_keeps_record(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    store = opened["store"]
    draft = {"cells": [[3, 0], [4, 1]], "deep": 0}
    excluded = [str(number) for number in range(1, 12)]
    first = _save(props, entry, store, draft, excluded)
    second = _save(props, entry, first["store"], draft, excluded)
    assert second["error_text"] == ""
    assert second["store"]["saved"] is True
    conn = blind.connect()
    try:
        frame = blind.frame_by_id(conn, store["frame_id"])
        assert json.loads(frame["excluded"]) == list(range(1, 12))
        assert blind.progress(conn, "sum-1", SIZE) == (1, 29)
    finally:
        conn.close()


def test_save_validation_error_keeps_draft(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    saved = _save(
        props,
        entry,
        opened["store"],
        {"cells": [[3, 0]], "deep": 0},
        [str(number) for number in range(1, 12)],
    )
    assert saved["error_style"]["display"] == "block"
    assert "draft" not in saved
    assert saved["store"] is no_update


def test_next_flow(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    store = opened["store"]
    saved = _save(
        props,
        entry,
        store,
        {"cells": [[3, 0], [4, 1]], "deep": 0},
        [str(number) for number in range(1, 12)],
    )
    kept = _open(props, entry, saved["store"], "0", "1", None)
    assert kept["store"] is no_update

    moved = _open(props, entry, saved["store"], "0", "1", "id-but-blind-next")
    assert moved["store"]["position"] == store["position"] + 1
    assert moved["draft"] == {"cells": [], "deep": 0}
    assert moved["excluded"] == []
    assert moved["progress"] == "Кадр 2 из 29"
    assert moved["next_disabled"] is True
    assert moved["save_disabled"] is False


def test_next_ignored_before_reveal(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    moved = _open(props, entry, opened["store"], "0", "1", "id-but-blind-next")
    assert moved["store"] is no_update


def test_finished_state(blind_db, entry) -> None:
    props = _props()
    conn = blind.connect()
    try:
        blind.ensure_plan(conn, "sum-1", "a.csv", ROWS, SIZE)
        for row in conn.execute("SELECT id FROM blind_frames").fetchall():
            blind.save_frame(conn, row["id"], 0, [[1, 0], [2, 1]], list(range(1, 12)), [], False)
    finally:
        conn.close()
    opened = _open(props, entry)
    assert opened["store"]["frame_id"] is None
    assert opened["progress"] == "Все 29 кадров размечены"
    assert opened["save_disabled"] is True
    figure, points = blind_ui.handle_figure(
        opened["store"], opened["draft"], "0", [], False, "1", entry
    )
    assert points == ""
    assert figure.layout.title.text == "Кадр не выбран"


def test_archive_change_resets(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    saved = _save(
        props,
        entry,
        opened["store"],
        {"cells": [[3, 0], [4, 1]], "deep": 0},
        [str(number) for number in range(1, 12)],
    )
    other = _props("sum-2")
    moved = _open(other, entry, saved["store"], "2", "5", None)
    assert moved["store"]["checksum"] == "sum-2"
    assert moved["store"]["saved"] is False
    assert moved["store"]["position"] == 0
    assert moved["draft"] == {"cells": [], "deep": 0}
    assert moved["excluded"] == []
    assert moved["candidates"] == []
    assert moved["thin"] is False
    assert moved["series_value"] == "2"
    assert moved["track_value"] == "5"
    assert moved["progress"] == "Кадр 1 из 29"


def test_thinned_core(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    store = opened["store"]
    excluded = [str(number) for number in range(1, 12)]
    figure, points = blind_ui.handle_figure(
        store, {"cells": [[3, 0]], "deep": 0}, "0", excluded, True, "1", entry
    )
    assert isinstance(figure, go.Figure)
    assert figure.layout.title.text is None
    assert points != ""

    conn = blind.connect()
    try:
        frame = blind.frame_by_id(conn, store["frame_id"])
    finally:
        conn.close()
    core = blind_ui._core(frame, 0, tuple(range(1, 12)), entry)
    assert not core.sum_tracks[:, :11].any()

    empty, text = blind_ui.handle_figure(
        store,
        {"cells": [], "deep": 0},
        "0",
        [str(number) for number in range(1, NUMS + 1)],
        True,
        "1",
        entry,
    )
    assert text == ""
    assert empty.layout.title.text == "Все числа исключены"


def test_click_sets_depth_and_anchor(blind_db, entry) -> None:
    props = _props()
    opened = _open(props, entry)
    store = opened["store"]
    conn = blind.connect()
    try:
        frame = blind.frame_by_id(conn, store["frame_id"])
    finally:
        conn.close()
    core = blind_ui._core(frame, 0, (), entry)
    x = 5
    deep = int(core.sum_tracks[x, 0])
    point = {"curveNumber": 5, "x": x, "y": deep}
    plain = blind_ui.handle_click(
        {"points": [point], "ctrl": False}, "0", store, {"cells": [], "deep": 0}, [], False, entry, None
    )
    assert plain[0] == {"cells": [], "deep": deep}

    ctrl = blind_ui.handle_click(
        {"points": [point], "ctrl": True}, "0", store, {"cells": [], "deep": 0}, [], False, entry, None
    )
    assert ctrl[0] == {"cells": [[x, deep]], "deep": 0}

    hidden = None
    for x_scan in range(core.matrix_size):
        for deep_scan in range(len(core.levels_fft)):
            passing = blind.passing_tracks(core.sum_tracks, x_scan, deep_scan)
            if passing and set(passing) <= set(range(1, 12)):
                hidden = {"curveNumber": 5, "x": x_scan, "y": deep_scan}
                break
        if hidden:
            break
    assert hidden is not None

    off = blind_ui.handle_click(
        {"points": [hidden], "ctrl": True},
        "0",
        store,
        {"cells": [], "deep": 0},
        [str(number) for number in range(1, 12)],
        False,
        entry,
        None,
    )
    assert off[0] is no_update
    assert off[1] == "В этой ячейке нет активных чисел"

    series = blind_ui.handle_click(
        None, "1", store, {"cells": [[1, 1]], "deep": 2}, [], False, entry, "id-blind-series"
    )
    assert series[0] == {"cells": [], "deep": 0}
