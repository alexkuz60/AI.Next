from __future__ import annotations

import base64

import numpy as np
import pytest
from dash import Patch, no_update

import callbacks as cb
import libdatas as ld
from state import CalcCache, ChancesCache, FileEntry, FileStore, PrognosisCache


def _content(text: str) -> str:
    return "data:text/csv;base64," + base64.b64encode(text.encode()).decode()


def test_upload_and_recalc() -> None:
    store = FileStore()
    cache = CalcCache()
    result = cb.handle_upload(
        _content("1\t2\n3\t4\n5\t6\n7\t8\n9\t10\n11\t12\n"),
        "t.csv",
        False,
        {},
        store,
        cache,
    )
    assert len(result) == 15
    assert result[12] == ""
    assert result[13]["display"] == "none"
    assert result[14] == {}
    props = result[3]
    assert props["nums"] == 12
    assert props["orders"] == 2

    recalc = cb.handle_recalc(
        "id-but-recalc",
        1,
        "1",
        1,
        5,
        0.5,
        "1",
        False,
        True,
        2,
        props,
        store,
        cache,
    )
    assert len(recalc) == len(cb.RECALC_OUTPUTS)
    assert recalc[6] == ""
    assert len(recalc[4][1].children) == 12
    head = recalc[4][0].children.children
    assert [cell.children for cell in head][:2] == ["track", "max deep"]
    assert recalc[1].layout.shapes[-1].fillcolor == "rgba(255,255,255,0.22)"
    assert [item["value"] for item in recalc[5]] == [str(i + 1) for i in range(12)]
    assert recalc[9] == {}

    patch, deep, props_after, cells = cb.handle_click(
        {"points": [{"curveNumber": 4, "y": 1}]},
        0.5,
        recalc[2],
        cache,
        recalc[8],
        recalc[9],
    )
    assert isinstance(patch, Patch)
    assert deep == 1
    assert props_after["deep"] == 1
    assert cells is cb.no_update

def test_handle_hints_returns_cards() -> None:
    store = FileStore()
    cache = CalcCache()
    upload = cb.handle_upload(
        _content("1\t2\n3\t4\n5\t6\n7\t8\n9\t10\n11\t12\n"),
        "t.csv",
        False,
        {},
        store,
        cache,
    )
    recalc = cb.handle_recalc(
        "id-but-recalc",
        1,
        "1",
        1,
        5,
        0.5,
        "1",
        False,
        False,
        0,
        upload[3],
        store,
        cache,
    )
    hints_children = cb.handle_hints(
        recalc[2],
        recalc[8],
        "1",
        1,
        5,
        cache,
        store,
        None,
    )
    assert hints_children is not None


def test_upload_rejects_text() -> None:
    store = FileStore()
    cache = CalcCache()
    result = cb.handle_upload(
        _content("date,value\n1,2\n"),
        "bad.csv",
        False,
        {},
        store,
        cache,
    )
    assert len(result) == 15
    assert "Не удалось загрузить файл" in result[12]
    assert result[13]["display"] == "block"


def test_recalc_missing_file() -> None:
    store = FileStore()
    cache = CalcCache()
    result = cb.handle_recalc(
        "id-but-recalc",
        1,
        "1",
        1,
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
    assert result[6] != ""
    assert result[7]["display"] == "block"


def test_diff_mode_and_drawer() -> None:
    props, icon = cb.handle_diff_mode(1, None, None, {"deep_mode": 0}, "id-mode-deep")
    assert props["deep_mode"] == 1
    assert icon is not None
    assert cb.handle_toggle_drawer(1, False) is True
    assert cb.handle_toggle_drawer(1, True) is False


def test_toggle_section_keeps_state_without_click() -> None:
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
    counts = sorted(
        len(entry["outputs_indices"])
        for entry in app.callback_map.values()
        if entry.get("outputs_indices")
    )
    for spec in (cb.UPLOAD_OUTPUTS, cb.RECALC_OUTPUTS, cb.CLICK_OUTPUTS):
        assert len(spec) in counts
    assert len(set(cb.UPLOAD_OUTPUTS)) == len(cb.UPLOAD_OUTPUTS)
    assert len(set(cb.RECALC_OUTPUTS)) == len(cb.RECALC_OUTPUTS)
    assert len(set(cb.CLICK_OUTPUTS)) == len(cb.CLICK_OUTPUTS)


def test_3d_modal() -> None:
    store = FileStore()
    cache = CalcCache()
    result = cb.handle_upload(
        _content("1\t2\n3\t4\n5\t6\n7\t8\n9\t10\n11\t12\n"),
        "t.csv",
        False,
        {},
        store,
        cache,
    )
    opened, fig = cb.handle_3d(1, result[2], cache)
    assert opened is True
    assert len(fig.data) == 1
    assert cb.handle_close_3d(1) is False


def _upload(store: FileStore, cache: CalcCache) -> tuple:
    return cb.handle_upload(
        _content("1\t2\n3\t4\n5\t6\n7\t8\n9\t10\n11\t12\n"),
        "t.csv",
        False,
        {},
        store,
        cache,
    )


def _full_recalc(store: FileStore, cache: CalcCache, props: dict, **overrides) -> tuple:
    params = {
        "triggered_id": "id-but-recalc",
        "sel_order": "1",
        "hist_back": 1,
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
        None,
        params.get("selected_cells"),
    )


def test_track_change_patches_and_reuses_core() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    track = _full_recalc(store, cache, props, triggered_id="id-track-select", sel_track="2")
    assert isinstance(track[0], Patch)
    assert track[2]["track_num"] == 1
    assert track[2]["calc_id"] == full[2]["calc_id"]
    locations = [op["location"] for op in track[0].to_plotly_json()["operations"]]
    assert ["data", 5, "x"] in locations
    assert ["data", 5, "y"] in locations
    assert ["layout", "shapes"] in locations


def test_balance_change_patches_domains() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    _full_recalc(store, cache, props)
    result = _full_recalc(
        store, cache, props, triggered_id="id-slider-balance", slider_val=0.8
    )
    assert isinstance(result[0], Patch)
    locations = [op["location"] for op in result[0].to_plotly_json()["operations"]]
    assert ["layout", "yaxis", "domain"] in locations
    assert ["layout", "yaxis2", "domain"] in locations


def test_balance_patch_keeps_section_titles() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    _full_recalc(store, cache, props)
    result = _full_recalc(
        store, cache, props, triggered_id="id-slider-balance", slider_val=0.8
    )
    locations = [op["location"] for op in result[0].to_plotly_json()["operations"]]
    assert ["layout", "annotations", 0, "y"] in locations
    assert ["layout", "annotations", 1, "y"] in locations
    assert ["layout", "annotations", 1, "text"] in locations


def test_deep_change_patches_waves_and_props() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    _full_recalc(store, cache, props)
    result = _full_recalc(
        store, cache, props, triggered_id="id-markov-deep", deep=1
    )
    assert isinstance(result[0], Patch)
    assert result[8]["deep"] == 1
    locations = [op["location"] for op in result[0].to_plotly_json()["operations"]]
    assert ["data", 0, "y"] in locations
    assert ["data", 3, "y"] in locations


def test_click_depth_survives_full_recalc() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    _patch, deep, props_after, _cells = cb.handle_click(
        {"points": [{"curveNumber": 4, "y": 1}]},
        0.5,
        full[2],
        cache,
        full[8],
        full[9],
    )
    again = _full_recalc(store, cache, props_after, deep=deep)
    assert again[8]["deep"] == deep
    assert again[0].layout.uirevision == full[0].layout.uirevision


def test_uirevision_changes_only_with_window() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    same_window = _full_recalc(store, cache, props, sel_track="2")
    other_window = _full_recalc(store, cache, props, m_size=4)
    assert same_window[0].layout.uirevision == full[0].layout.uirevision
    assert other_window[0].layout.uirevision != full[0].layout.uirevision


def test_click_ignores_wave_traces() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    result = cb.handle_click(
        {"points": [{"curveNumber": 0, "y": 1}]},
        0.5,
        full[2],
        cache,
        full[8],
        full[9],
    )
    assert result == (cb.no_update,) * 4


def test_ctrl_click_toggles_cell() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    click = {"points": [{"curveNumber": 4, "x": 2, "y": 1}], "ctrl": True}

    patch, deep, props_after, cells = cb.handle_click(
        click, 0.5, full[2], cache, full[8], full[9]
    )
    assert isinstance(patch, Patch)
    assert deep is cb.no_update
    assert props_after is cb.no_update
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

    again = cb.handle_click(click, 0.5, full[2], cache, full[8], cells)
    assert again[3] == {"1": []}


def test_ctrl_click_outside_matrix_is_ignored() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    for point in (
        {"curveNumber": 4, "x": 99, "y": 1},
        {"curveNumber": 4, "x": 1, "y": 99},
        {"curveNumber": 0, "x": 1, "y": 1},
    ):
        result = cb.handle_click(
            {"points": [point], "ctrl": True},
            0.5,
            full[2],
            cache,
            full[8],
            full[9],
        )
        assert result == (cb.no_update,) * 4


def test_cells_cleared_on_window_change() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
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
    assert order[9] == cells

    hist = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-hist-back",
        hist_back=2,
        selected_cells=cells,
    )
    assert hist[9] == {}


def test_cells_kept_per_order() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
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
    assert second[9] == cells
    assert second[0].layout.shapes[-1].x0 == 1.5

    first = _full_recalc(
        store,
        cache,
        props,
        triggered_id="id-order-select",
        sel_order="1",
        selected_cells=cells,
    )
    assert first[9] == cells
    assert first[0].layout.shapes[-1].x0 == 0.5


def test_cells_pruned_on_matrix_shrink() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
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
    assert result[9] == {"1": [[0, 0]]}


def test_sync_chance_methods_disables_homo_without_cells() -> None:
    data, value = cb.sync_chance_methods([], ["test-marker", "homo"])
    assert [item.get("disabled", False) for item in data] == [False, True]
    assert value == ["test-marker"]

    data, value = cb.sync_chance_methods([[1, 0]], ["test-marker"])
    assert [item.get("disabled", False) for item in data] == [False, False]
    assert value is cb.no_update

    data, value = cb.sync_chance_methods(
        {"1": [[1, 0]], "2": []}, ["test-marker", "homo"], 2
    )
    assert [item.get("disabled", False) for item in data] == [False, True]
    assert value == ["test-marker"]


def test_handle_chances_sums_methods_and_orders() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    chances_cache = ChancesCache()

    single = cb.handle_chances(
        ["test-marker", "homo"],
        False,
        [[0, 0]],
        full[2],
        "1",
        props,
        1,
        5,
        cache,
        store,
        chances_cache,
    )
    total = cb.handle_chances(
        ["test-marker", "homo"],
        True,
        [[0, 0]],
        full[2],
        "1",
        props,
        1,
        5,
        cache,
        store,
        chances_cache,
    )

    assert sum(single.data[0].x) == pytest.approx(100.0)
    assert sum(total.data[0].x) == pytest.approx(100.0)
    assert list(single.data[0].x) != list(total.data[0].x)
    assert len(chances_cache) == 2
    assert (
        cb.handle_chances(
            ["test-marker"], False, [], None, "1", props, 1, 5, cache, store
        )
        is cb.no_update
    )


def test_cells_kept_on_track_change() -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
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
    assert result[9] == cells
    shapes = next(
        op["params"]["value"]
        for op in result[0].to_plotly_json()["operations"]
        if op["location"] == ["layout", "shapes"]
    )
    assert shapes[-1]["fillcolor"] == "white"


def test_handle_prognosis_uses_cache() -> None:
    store, calc_cache = FileStore(), CalcCache()
    props = _upload(store, calc_cache)[3]
    cache = PrognosisCache()

    fig = cb.handle_prognosis(props, 3, False, 1, 2, store, cache)
    assert len(fig.data) == 4
    assert len(cache) == 1
    assert list(fig.layout.xaxis.range) == [1, 2]

    fig2 = cb.handle_prognosis(props, 3, False, 2, 2, store, cache)
    assert len(cache) == 2
    assert fig2.layout.xaxis.range is None
    assert max(fig2.data[0].x) == 2


def test_handle_recalc_missing_file_keeps_error_outputs() -> None:
    store, cache = FileStore(), CalcCache()
    props = {"upload_id": "missing", "nums": 20, "orders": 4, "deep_mode": 0}
    result = cb.handle_recalc(
        "id-order-select", 1, "1", 1, 200, 0.5, "1",
        False, False, 0, props, store, cache,
    )
    assert result[6] is not None
    assert result[7] is not None
    assert result[8] is no_update


def test_recalc_sorted_toggle_uses_raw_archive(csv_4x20: np.ndarray) -> None:
    store, cache = FileStore(), CalcCache()
    upload_id = store.put(
        FileEntry(filename="4x20.csv", data=csv_4x20, nums=20, orders=4)
    )
    props = {"upload_id": upload_id, "nums": 20, "orders": 4, "deep_mode": 0}

    plain = cb.handle_recalc(
        "id-but-recalc", 1, "1", 1, 5, 0.5, "1", False, False, 0, props, store, cache
    )
    sorted_rows = cb.handle_recalc(
        "id-but-recalc", 1, "1", 1, 5, 0.5, "1", True, False, 0, props, store, cache
    )

    assert plain[0].to_json() != sorted_rows[0].to_json()
    assert plain[8]["sorted"] is False
    assert sorted_rows[8]["sorted"] is True
    assert np.array_equal(store.get(upload_id).data, csv_4x20)


def test_track_options_respect_sorted_flag() -> None:
    data = np.array([[4, 1], [1, 4], [2, 3], [3, 2]])
    store = FileStore()
    upload_id = store.put(
        FileEntry(filename="t.csv", data=data, nums=4, orders=2)
    )
    base = {"upload_id": upload_id, "nums": 4, "orders": 2, "deep_mode": 0}

    sorted_options = cb.handle_track_options(
        None, {**base, "sorted": True}, 1, "1", store
    )
    raw_options = cb.handle_track_options(
        None, {**base, "sorted": False}, 1, "1", store
    )

    assert sorted_options[0]["label"] == f"{ld.WIN_TRACK_ICON} Track 1"
    assert raw_options[3]["label"] == f"{ld.WIN_TRACK_ICON} Track 4"


def test_chances_gate_sets_and_clears() -> None:
    import handlers as hd

    click = {"points": [{"x": 42.0, "y": 3}]}
    assert hd.handle_chances_gate(click, None) == {
        "gate": 42.0,
        "dim": True,
        "off": [],
    }
    assert hd.handle_chances_gate(click, {"gate": 42.0, "dim": True}) == {
        "gate": None,
        "dim": False,
        "off": [],
    }
    assert hd.handle_chances_gate({"points": [{"x": 30.0}]}, {"gate": 42.0}) == {
        "gate": 30.0,
        "dim": True,
        "off": [],
    }


def test_chances_gate_uses_cursor_position() -> None:
    import handlers as hd

    click = {"x": 27.4, "track": 9, "points": [{"x": 31.0, "y": 9}]}
    assert hd.handle_chances_gate(click, None) == {
        "gate": 27.4,
        "dim": True,
        "off": [],
    }


def test_chances_ctrl_click_toggles_single_track() -> None:
    import handlers as hd

    click = {"x": 42.0, "track": 3, "ctrl": True}
    assert hd.handle_chances_gate(click, None) == {
        "gate": None,
        "dim": False,
        "off": [3],
    }
    assert hd.handle_chances_gate(
        click, {"gate": 42.0, "dim": True, "off": [3, 7]}
    ) == {"gate": 42.0, "dim": True, "off": [7]}
    assert hd.handle_chances_gate(
        {"x": 42.0, "track": 5, "ctrl": True}, {"gate": 42.0, "dim": True, "off": [3]}
    ) == {"gate": 42.0, "dim": True, "off": [3, 5]}


def test_chances_gate_ignores_empty_click() -> None:
    import handlers as hd

    assert hd.handle_chances_gate(None, None) is no_update
    assert hd.handle_chances_gate({"points": []}, None) is no_update
    assert hd.handle_chances_gate({"points": [{"x": None}]}, None) is no_update


def test_thinned_tracks_merges_picked_and_gate() -> None:
    import handlers as hd

    chances = [10.0, 40.0, 50.0]
    assert hd._thinned_tracks(chances, None, [2], 3) == [2]
    assert hd._thinned_tracks(chances, 45.0, [2], 3) == [1, 2]
    assert hd._thinned_tracks(chances, 45.0, None, 3) == [1, 2]
    assert hd._thinned_tracks(chances, 15.0, None, 3) == [1]
    assert hd._thinned_tracks(chances, None, [9], 3) == []


def test_track_options_follow_off_tracks(csv_4x20: np.ndarray) -> None:
    import handlers as hd

    store = FileStore()
    upload_id = store.put(
        FileEntry(filename="4x20.csv", data=csv_4x20, nums=20, orders=4)
    )
    props = {"upload_id": upload_id, "nums": 20, "orders": 4}
    data = hd.handle_track_options({"off": [4]}, props, 1, "1", store)
    assert len(data) == 20
    assert [item["value"] for item in data if item["disabled"]] == ["4"]
    assert hd.handle_track_options(None, None, 1, "1", store) is no_update


def test_reset_off_clears_gate_and_restores_matrix(csv_4x20: np.ndarray) -> None:
    store, cache = FileStore(), CalcCache()
    props = _upload(store, cache)[3]
    full = _full_recalc(store, cache, props)
    thinned = cb.handle_recalc(
        "id-but-recalc", 1, "1", 1, 5, 0.5, "1", False, False, 0,
        props, store, cache, None, None, ["test-marker"], False, None,
        gate=5.0, off_tracks=[3],
    )
    assert thinned[10] is no_update
    assert not np.array_equal(
        np.asarray(thinned[0].data[4].z, dtype=float),
        np.asarray(full[0].data[4].z, dtype=float),
        equal_nan=True,
    )

    reset = cb.handle_recalc(
        "id-but-reset-off", 1, "1", 1, 5, 0.5, "1", False, False, 0,
        props, store, cache, None, None, ["test-marker"], False, None,
        gate=5.0, off_tracks=[3],
    )
    assert reset[10] == {"gate": None, "dim": False, "off": []}
    assert np.array_equal(
        np.asarray(reset[0].data[4].z, dtype=float),
        np.asarray(full[0].data[4].z, dtype=float),
        equal_nan=True,
    )
    assert [item["disabled"] for item in reset[5]] == [False] * props["nums"]


def test_chances_all_orders_uses_per_order_cells(csv_4x20: np.ndarray) -> None:
    import handlers as hd
    import pipeline

    entry = FileEntry(filename="4x20.csv", data=csv_4x20, nums=20, orders=4)
    core = pipeline.compute_core(csv_4x20[1:6, 0], 5, 20, 0, 0)
    cell_store = {"1": [[0, 0]], "2": [[1, 1]]}
    got = hd._chances_values(
        core, ["homo"], cell_store, True, entry, "u", 0, 1, 5, False, None
    )

    expected = np.zeros(20)
    for idx in range(4):
        cells = cell_store.get(str(idx + 1), [])
        chances, sum_tracks = pipeline.compute_chances(csv_4x20[1:6, idx], 5, 20)
        expected += np.asarray(
            pipeline.chances_for_methods(chances, sum_tracks, ["homo"], cells)
        )

    assert got == pytest.approx(expected.tolist())
