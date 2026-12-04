from __future__ import annotations

import base64

from dash import Patch

import callbacks as cb
from state import CalcCache, FileStore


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
    assert len(result) == 14
    assert result[12] == ""
    assert result[13]["display"] == "none"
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
    assert len(recalc) == 9
    assert recalc[6] == ""
    assert len(recalc[4][1].children) == 12
    head = recalc[4][0].children.children
    assert [cell.children for cell in head][:2] == ["track", "max deep"]
    assert recalc[1].layout.shapes[-1].line.color == "white"
    assert [item["value"] for item in recalc[5]] == [str(i + 1) for i in range(12)]

    patch, deep, props_after = cb.handle_click(
        {"points": [{"curveNumber": 4, "y": 1}]},
        0.5,
        recalc[2],
        cache,
        recalc[8],
    )
    assert isinstance(patch, Patch)
    assert deep == 1
    assert props_after["deep"] == 1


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
    assert len(result) == 14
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
    assert result[7] != ""
    assert result[8]["display"] == "block"


def test_diff_mode_and_drawer() -> None:
    props, icon = cb.handle_diff_mode(1, None, None, {"deep_mode": 0}, "id-mode-deep")
    assert props["deep_mode"] == 1
    assert icon is not None
    assert cb.handle_toggle_drawer(1, False) is True
    assert cb.handle_toggle_drawer(1, True) is False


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
    _patch, deep, props_after = cb.handle_click(
        {"points": [{"curveNumber": 4, "y": 1}]},
        0.5,
        full[2],
        cache,
        full[8],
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
    )
    assert result == (cb.no_update, cb.no_update, cb.no_update)
