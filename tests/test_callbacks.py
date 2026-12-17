from __future__ import annotations

import base64

import numpy as np
import pytest
from dash import Patch, no_update

import callbacks as cb
import handlers as hd
import journal
import libdatas as ld
import research_ui as ru
import trajectory as tj
from state import CalcCache, FileEntry, FileStore


def _content(text: str) -> str:
    return "data:text/csv;base64," + base64.b64encode(text.encode()).decode()


SMALL_CSV = "1\t2\n3\t4\n5\t6\n7\t8\n9\t10\n11\t12\n"


def _upload(store: FileStore, cache: CalcCache) -> tuple:
    return cb.handle_upload(_content(SMALL_CSV), "t.csv", False, {}, store, cache)


def _full_recalc(store: FileStore, cache: CalcCache, props: dict, **overrides) -> tuple:
    params = {
        "triggered_id": "id-but-recalc",
        "sel_order": "1",
        "hist_back": 0,
        "m_size": 5,
        "slider_val": 0.5,
        "sel_track": "1",
        "sorted_flag": False,
        "calc_f": False,
        "deep": 0,
    }
    params.update(overrides)
    return cb.handle_recalc(
        params["triggered_id"],
        1,
        params["sel_order"],
        params["hist_back"],
        params["m_size"],
        params["slider_val"],
        params["sel_track"],
        params["sorted_flag"],
        params["calc_f"],
        params["deep"],
        props,
        store,
        cache,
        params.get("selected_cells"),
        group=params.get("group"),
    )


def test_upload_and_recalc() -> None:
    store = FileStore()
    cache = CalcCache()
    result = _upload(store, cache)
    assert len(result) == len(cb.UPLOAD_OUTPUTS)
    assert result[10] == ""
    assert result[11]["display"] == "none"
    assert result[12] == {}
    props = result[2]
    assert props["nums"] == 12
    assert props["orders"] == 2

    recalc = _full_recalc(store, cache, props)
    assert len(recalc) == len(cb.RECALC_OUTPUTS)
    assert recalc[4] == ""
    assert len(recalc[3]) == 12
    assert recalc[7] == {}

    patch, deep, props_after, cells = cb.handle_click(
        {"points": [{"curveNumber": 4, "y": 1}]},
        0.5,
        recalc[1],
        cache,
        recalc[6],
        recalc[7],
    )
    assert isinstance(patch, Patch)
    assert deep == 1
    assert props_after["deep"] == 1
    assert cells is no_update


def test_upload_rejects_text() -> None:
    store = FileStore()
    cache = CalcCache()
    result = cb.handle_upload(
        _content("date,value\n1,2\n"), "bad.csv", False, {}, store, cache
    )
    assert len(result) == len(cb.UPLOAD_OUTPUTS)
    assert "Не удалось загрузить файл" in result[10]
    assert result[11]["display"] == "block"


def test_recalc_group_keeps_figure() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    result = _full_recalc(store, cache, props, hist_back=1, group=True)

    assert result[0] is no_update
    assert result[1] is no_update
    assert result[6]["group"] is True
    labels = [item["label"] for item in result[3]]
    assert sum(label.startswith(ld.WIN_TRACK_ICON) for label in labels) == 2


def test_recalc_missing_file() -> None:
    store = FileStore()
    cache = CalcCache()
    result = cb.handle_recalc(
        "id-but-recalc",
        1,
        "1",
        0,
        5,
        0.5,
        "1",
        False,
        False,
        0,
        {"upload_id": "missing"},
        store,
        cache,
    )
    assert result[4] != ""
    assert result[5]["display"] == "block"


def test_diff_mode_and_toggle() -> None:
    props, icon = cb.handle_diff_mode(1, None, None, {"deep_mode": 0}, "id-mode-deep")
    assert props["deep_mode"] == 1
    assert icon is not None
    assert cb.handle_toggle_section(None, True) is True
    assert cb.handle_toggle_section(0, False) is False
    assert cb.handle_toggle_section(1, True) is False
    assert cb.handle_toggle_section(2, False) is True


def test_outputs_fills_missing_names_with_no_update() -> None:
    result = cb.outputs(cb.CLICK_OUTPUTS, deep=3)
    assert len(result) == len(cb.CLICK_OUTPUTS)
    assert result[1] == 3
    assert all(item is no_update for index, item in enumerate(result) if index != 1)


def test_outputs_rejects_unknown_names() -> None:
    with pytest.raises(KeyError):
        cb.outputs(cb.CLICK_OUTPUTS, bogus=1)


def test_output_specs_match_registered_callbacks() -> None:
    from dash import Dash

    import app_next

    app = app_next.app
    assert isinstance(app, Dash)
    counts = {
        len(entry["outputs_indices"])
        for entry in app.callback_map.values()
        if entry.get("outputs_indices")
    }
    for spec in (
        cb.UPLOAD_OUTPUTS,
        cb.RECALC_OUTPUTS,
        cb.CLICK_OUTPUTS,
        cb.TRAJECTORY_OUTPUTS,
        cb.HISTORY_OUTPUTS,
        cb.WAVE_OUTPUTS,
    ):
        assert len(spec) in counts
        assert len(set(spec)) == len(spec)


def test_3d_modal() -> None:
    store = FileStore()
    cache = CalcCache()
    result = _upload(store, cache)
    opened, fig = cb.handle_3d(1, result[1], cache)
    assert opened is True
    assert len(fig.data) == 1
    assert cb.handle_close_3d(1) is False


def test_track_change_patches_and_reuses_core() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    full = _full_recalc(store, cache, props)
    track = _full_recalc(store, cache, props, triggered_id="id-track-select", sel_track="2")
    assert isinstance(track[0], Patch)
    assert track[1]["track_num"] == 1
    assert track[1]["calc_id"] == full[1]["calc_id"]
    locations = [op["location"] for op in track[0].to_plotly_json()["operations"]]
    assert ["data", 5, "x"] in locations
    assert ["data", 5, "y"] in locations
    assert ["layout", "shapes"] in locations


def test_balance_change_patches_domains() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    _full_recalc(store, cache, props)
    result = _full_recalc(
        store, cache, props, triggered_id="id-slider-balance", slider_val=0.8
    )
    assert isinstance(result[0], Patch)
    locations = [op["location"] for op in result[0].to_plotly_json()["operations"]]
    assert ["layout", "yaxis", "domain"] in locations
    assert ["layout", "yaxis2", "domain"] in locations
    assert ["layout", "annotations", 0, "y"] in locations
    assert ["layout", "annotations", 1, "text"] in locations


def test_deep_change_patches_waves_and_props() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    _full_recalc(store, cache, props)
    result = _full_recalc(
        store, cache, props, triggered_id="id-markov-deep", deep=1
    )
    assert isinstance(result[0], Patch)
    assert result[6]["deep"] == 1
    locations = [op["location"] for op in result[0].to_plotly_json()["operations"]]
    assert ["data", 0, "y"] in locations
    assert ["data", 3, "y"] in locations


def test_click_depth_survives_full_recalc() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    full = _full_recalc(store, cache, props)
    _patch, deep, props_after, _cells = cb.handle_click(
        {"points": [{"curveNumber": 4, "y": 1}]},
        0.5,
        full[1],
        cache,
        full[6],
        full[7],
    )
    again = _full_recalc(store, cache, props_after, deep=deep)
    assert again[6]["deep"] == deep
    assert again[0].layout.uirevision == full[0].layout.uirevision


def test_uirevision_changes_only_with_window() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    full = _full_recalc(store, cache, props)
    same_window = _full_recalc(store, cache, props, sel_track="2")
    other_window = _full_recalc(store, cache, props, m_size=4)
    assert same_window[0].layout.uirevision == full[0].layout.uirevision
    assert other_window[0].layout.uirevision != full[0].layout.uirevision


def test_click_ignores_wave_traces() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    full = _full_recalc(store, cache, props)
    result = cb.handle_click(
        {"points": [{"curveNumber": 0, "y": 1}]},
        0.5,
        full[1],
        cache,
        full[6],
        full[7],
    )
    assert result == (no_update,) * 4


def test_ctrl_click_toggles_cell() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    full = _full_recalc(store, cache, props)
    click = {"points": [{"curveNumber": 4, "x": 2, "y": 1}], "ctrl": True}

    patch, deep, props_after, cells = cb.handle_click(
        click, 0.5, full[1], cache, full[6], full[7]
    )
    assert isinstance(patch, Patch)
    assert deep is no_update
    assert props_after is no_update
    assert cells == {"1": [[2, 1]]}

    shapes = next(
        op["params"]["value"]
        for op in patch.to_plotly_json()["operations"]
        if op["location"] == ["layout", "shapes"]
    )
    assert shapes[-1]["fillcolor"] == "white"
    assert shapes[-1]["x0"] == 1.5
    assert shapes[-1]["x1"] == 2.5
    assert shapes[-1]["y0"] == 0.5
    assert shapes[-1]["y1"] == 1.5

    again = cb.handle_click(click, 0.5, full[1], cache, full[6], cells)
    assert again[3] == {"1": []}


def test_ctrl_click_outside_matrix_is_ignored() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    full = _full_recalc(store, cache, props)
    for point in (
        {"curveNumber": 4, "x": 99, "y": 1},
        {"curveNumber": 4, "x": 1, "y": 99},
        {"curveNumber": 0, "x": 1, "y": 1},
    ):
        result = cb.handle_click(
            {"points": [point], "ctrl": True},
            0.5,
            full[1],
            cache,
            full[6],
            full[7],
        )
        assert result == (no_update,) * 4


def test_cells_cleared_on_window_change() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    _full_recalc(store, cache, props)
    cells = {"1": [[1, 0], [2, 1]]}

    order = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-order-select",
        sel_order="2",
        selected_cells=cells,
    )
    assert order[7] == cells

    hist = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-hist-back",
        hist_back=2,
        selected_cells=cells,
    )
    assert hist[7] == {}


def test_cells_kept_per_order() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    _full_recalc(store, cache, props)
    cells = {"1": [[1, 0]], "2": [[2, 1]]}

    second = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-order-select",
        sel_order="2",
        selected_cells=cells,
    )
    assert second[7] == cells
    assert second[0].layout.shapes[-1].x0 == 1.5

    first = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-order-select",
        sel_order="1",
        selected_cells=cells,
    )
    assert first[7] == cells
    assert first[0].layout.shapes[-1].x0 == 0.5


def test_cells_pruned_on_matrix_shrink() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    _full_recalc(store, cache, props)
    cells = {"1": [[0, 0], [4, 1], [3, 2]]}

    result = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-matrix-size",
        m_size=3,
        selected_cells=cells,
    )
    assert result[7] == {"1": [[0, 0]]}


def test_cells_kept_on_track_change() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[2]
    _full_recalc(store, cache, props)
    cells = {"1": [[1, 0]]}

    result = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-track-select",
        sel_track="2",
        selected_cells=cells,
    )
    assert result[7] == cells
    shapes = next(
        op["params"]["value"]
        for op in result[0].to_plotly_json()["operations"]
        if op["location"] == ["layout", "shapes"]
    )
    assert shapes[-1]["fillcolor"] == "white"


def test_recalc_sorted_toggle_uses_raw_archive(csv_4x20: np.ndarray) -> None:
    store, cache = FileStore(), CalcCache()
    upload_id = store.put(
        FileEntry(filename="4x20.csv", data=csv_4x20, nums=20, orders=4)
    )
    props = {"upload_id": upload_id, "nums": 20, "orders": 4, "deep_mode": 0}

    plain = _full_recalc(store, cache, props)
    sorted_rows = _full_recalc(store, cache, props, sorted_flag=True)

    assert plain[0].to_json() != sorted_rows[0].to_json()
    assert plain[6]["sorted"] is False
    assert sorted_rows[6]["sorted"] is True
    assert np.array_equal(store.get(upload_id).data, csv_4x20)


def test_track_options_respect_sorted_flag() -> None:
    data = np.array([[4, 1], [1, 4], [2, 3], [3, 2]])
    store = FileStore()
    upload_id = store.put(
        FileEntry(filename="t.csv", data=data, nums=4, orders=2)
    )
    base = {"upload_id": upload_id, "nums": 4, "orders": 2, "deep_mode": 0}

    sorted_options = cb.handle_track_options({**base, "sorted": True}, 1, "1", store)
    raw_options = cb.handle_track_options({**base, "sorted": False}, 1, "1", store)

    assert sorted_options[0]["label"] == f"{ld.WIN_TRACK_ICON} Track 1"
    assert raw_options[3]["label"] == f"{ld.WIN_TRACK_ICON} Track 4"
    assert cb.handle_track_options(None, 1, "1", store) is no_update


def test_handle_hints_placeholder_without_calc() -> None:
    children = cb.handle_hints(None, None, "1", 240, 0, "1", False)
    assert children is not None
    assert "Подсказки" in str(children)


def test_handle_hints_returns_cards_or_note() -> None:
    store, cache = FileStore(), CalcCache()
    upload = _upload(store, cache)
    recalc = _full_recalc(store, cache, upload[2])
    children = cb.handle_hints(
        recalc[1], recalc[6], "1", 240, 0, "1", False
    )
    assert children is not None


def test_trajectory_outputs_have_seven_slots() -> None:
    result = cb.handle_trajectories("1", 240, 0, "1", False, None)
    assert len(result) == len(cb.TRAJECTORY_OUTPUTS)
    assert all(item is not None for item in result)


def test_trajectory_archive_without_card() -> None:
    data = np.array([[1, 2], [3, 4], [5, 6]])
    result = cb.handle_trajectories("1", 240, 0, "1", False, None, data=data, m_size=2)
    archive = result[cb.TRAJECTORY_OUTPUTS.index("archive")]
    assert "Order 2" in str(archive)
    assert "лидер" in str(archive)


def test_archive_cut_rows_and_steps() -> None:
    data = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
    rows, columns, styles, col_styles = hd.archive_cut(data, 2, 4, 3, 1, None, 1)
    assert [title for _, title in columns] == ["№", "Order 1", "Order 2", "Кандидаты"]
    assert [row["row"] for row in rows] == [1, 2, 3]
    assert [row["order1"] for row in rows] == [3, 5, 7]
    assert [row["order2"] for row in rows] == [4, 6, 8]
    newest = hd.archive_cut(data, 2, 5, 3, 0, None, 1)[0]
    assert newest[0]["order2"] == 2
    assert newest[1:] == rows[:2]
    assert [row["next"] for row in rows] == ["", "", ""]
    assert styles == {(0, index): hd.FRAME_STYLE for index in (1, 2)}
    assert col_styles == {0: hd.FRAME_STYLE, 3: hd.NEXT_STYLE}
    assert len(hd.archive_cut(data, 1, 1, 5, 4, None, 1)[0]) == 1


def test_archive_cut_next_candidates() -> None:
    data = np.array([[1, 2], [3, 4], [5, 6]])
    rows, _, _, _ = hd.archive_cut(data, 1, 3, 2, 0, None, 1, {2: (3, 7), 3: (5,)})
    assert [(row["row"], row["next"]) for row in rows] == [(0, "5"), (1, "3, 7")]
    assert rows[0]["order1"] == 1


def test_archive_cut_highlights_tracks() -> None:
    data = np.array([[1, 2], [3, 4], [5, 6]])
    card = {
        "лидер": {"треки": [5]},
        "решение": {"трек": 6, "кандидаты": [6, 3]},
    }
    rows, columns, styles, _ = hd.archive_cut(data, 1, 3, 3, 0, card, 2)
    assert styles[(2, 1)] == {**hd.FRAME_STYLE, **hd.LEADER_STYLE}
    assert styles[(1, 1)] == {**hd.FRAME_STYLE, **hd.CANDIDATE_STYLE}
    assert styles[(2, 2)] == {**hd.FRAME_STYLE, **hd.CANDIDATE_STYLE}
    assert styles[(0, 2)] == {**hd.FRAME_STYLE, **hd.SELECTED_STYLE}


def test_archive_cut_candidate_counts() -> None:
    data = np.arange(1, 13).reshape(6, 2)
    next_map = {3: (3, 7), 2: (7,), 1: (9,)}
    rows, _, _, _ = hd.archive_cut(data, 1, 3, 3, 0, None, 1, next_map)
    steps = [3 - position for position in range(len(rows))]
    counts = hd.candidate_counts(next_map, steps)
    assert counts == {3: 1, 7: 2, 9: 1}
    assert hd.candidate_counts(None, steps) == {}


def test_archive_cut_without_data() -> None:
    rows, columns, styles, _ = hd.archive_cut(None, 1, 1, 5, 0, None, 1)
    assert rows == []
    assert [title for _, title in columns] == ["№", "Order 1", "Order 2", "Order 3", "Order 4", "Кандидаты"]
    assert styles == {}


def test_history_outputs_have_three_slots() -> None:
    result = cb.handle_history("1", 240, 0, False, None, None, None)
    assert len(result) == len(cb.HISTORY_OUTPUTS)
    assert result[0] is not None


def test_wave_outputs_have_four_slots() -> None:
    result = cb.handle_wave("1", 240, 0, False, None, 0.125, 32, [], None)
    assert len(result) == len(cb.WAVE_OUTPUTS)
    assert all(item is not None for item in result)


def test_observer_returns_content() -> None:
    children = cb.handle_observer("1", 240, 0, False, None, "1")
    assert children is not None


def test_history_goto_without_click_keeps_value() -> None:
    assert cb.handle_history_goto(None, "7001", "1", 240, False, None) is no_update
    assert cb.handle_history_facts(None, "1", 240, 0, False, None) is no_update


def _ready_run() -> ru.RunRef:
    conn = ru.connect()
    try:
        run = ru.pick_run(conn, 1, 240)
    finally:
        if conn is not None:
            conn.close()
    if run is None:
        pytest.skip("нет готового запуска: журнал data/trajectory.db не собран")
    return run


def test_archive_comes_from_verified_run() -> None:
    run = _ready_run()
    archive = hd._archive(run)
    assert archive is not None
    assert archive.path == run.path
    assert archive.checksum == run.checksum
    assert hd._archive(None) is None


def test_pick_run_filters_source_and_algorithm(tmp_path) -> None:
    conn = journal.connect(tmp_path / "runs.db")
    journal.ensure_schema(conn)
    with conn:
        conn.execute(
            "INSERT INTO sources (id, path, checksum, rows, created_at) "
            "VALUES (1, 'a.csv', 'aa', 10, 'now')"
        )
        conn.execute(
            "INSERT INTO runs (id, source_id, order_no, window, algorithm, "
            "off_tracks, started_at, state) VALUES (1, 1, 1, 240, ?, '[]', 'now', ?)",
            (tj.ALGORITHM, journal.STATE_READY),
        )
    assert ru.pick_run(conn, 1, 240).id == 1
    assert ru.pick_run(conn, 1, 240, checksum="aa").id == 1
    assert ru.pick_run(conn, 1, 240, checksum="bb") is None
    assert ru.pick_run(conn, 1, 240, algorithm="trajectory-2") is None
    assert ru.pick_run(conn, 1, 240, sorted_flag=True) is None
    conn.close()


def test_upload_with_foreign_name_shows_no_journal_card() -> None:
    store, cache = FileStore(), CalcCache()
    result = cb.handle_upload(
        _content(SMALL_CSV), "csv_data/4x20.csv", False, {}, store, cache
    )
    props = result[2]
    scenarios = cb.handle_trajectories("1", 240, 0, "1", False, props)[4]
    history = cb.handle_history("1", 240, 0, False, props, None, None)[0]
    assert "Нет готового запуска" in str(scenarios)
    assert "Нет готового запуска" in str(history)


def test_history_hides_facts_of_another_frame() -> None:
    run = _ready_run()
    shown = cb.handle_history("1", 240, 0, False, None, None, {"open": True, "t": run.rows})
    stale = cb.handle_history("1", 240, 1, False, None, None, {"open": True, "t": run.rows})
    assert "Открытые факты" in str(shown[0])
    assert "Открытые факты" not in str(stale[0])


def test_history_frames_stop_at_current_frame() -> None:
    run = _ready_run()
    result = cb.handle_history("1", 240, 1, False, None, None, None)
    assert result[1]
    assert max(int(item["value"]) for item in result[1]) <= run.rows - 1


def test_facts_table_speaks_in_h_back() -> None:
    _ready_run()
    result = cb.handle_history(
        "1", 240, 9, False, None, None, {"open": True, "t": 6992}, "id-hist-back"
    )
    text = str(result[0])
    assert "TableTh('H-back')" in text
    assert "TableTd('8')" in text


def test_history_frame_follows_h_back() -> None:
    _ready_run()
    stale = cb.handle_history("1", 240, 1, False, None, "281", None, "id-hist-back")
    assert stale[2] is None
    kept = cb.handle_history("1", 240, 1, False, None, "281", None, "id-history-frame")
    assert kept[2] == "281"
    assert stale[1][0]["label"].startswith("H-back 9 ·")


def test_wave_and_observer_speak_in_h_back() -> None:
    _ready_run()
    wave = cb.handle_wave("1", 240, 100, False, None, 0.125, 32, [], None)
    assert "H-back 100: плюс" in str(wave[3])
    observer = str(cb.handle_observer("1", 240, 9, False, None, "1"))
    assert "TableTh('H-back')" in observer
    assert "контрпример H-back" in observer or "контрпример не найден" in observer


def test_short_history_reports_note() -> None:
    run = _ready_run()
    hist_back = run.rows - run.window + 1
    result = cb.handle_history("1", 240, hist_back, False, None, None, None)
    assert "меньше окна" in str(result[0])
