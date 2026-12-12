from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

import libdatas as ld
from layout import format_duration, historyContent, mrTableData


def test_format_duration() -> None:
    assert format_duration(5) == "5.0 с"
    assert format_duration(65) == "1 мин 5 с"
    assert format_duration(3660) == "1 ч 1 мин"


def _table() -> pd.DataFrame:
    df = pd.DataFrame(
        {"M0": ["[1]", "", "[2]"], "M1": ["", "[0]", ""]},
        index=[0, 1, 2],
    )
    df.index.name = "track"
    return df


def _rows(children: list) -> list:
    return children[1].children


def _cells(row) -> list:
    return [cell.children for cell in row.children]


def _props(cell) -> dict:
    return cell.to_plotly_json()["props"]


def test_mr_table_head() -> None:
    children = mrTableData(_table())
    head = children[0].children.children
    assert [cell.children for cell in head] == ["track", "max deep", "M0", "M1"]


def test_mr_table_numbering_starts_at_one() -> None:
    children = mrTableData(_table())
    assert [_cells(row)[0] for row in _rows(children)] == ["1", "2", "3"]


def test_mr_table_plain_rows() -> None:
    children = mrTableData(_table())
    rows = _rows(children)
    assert _cells(rows[0]) == ["1", "", "[1]", ""]
    assert _cells(rows[1]) == ["2", "", "", "[0]"]
    assert _cells(rows[2]) == ["3", "", "[2]", ""]


def test_mr_table_max_deep_column() -> None:
    children = mrTableData(_table(), track_max_deep=[5, 0, 7])
    rows = _rows(children)
    assert [_cells(row)[1] for row in rows] == ["5", "0", "7"]


def test_mr_table_total_row() -> None:
    children = mrTableData(_table())
    foot = children[2].children
    assert _cells(foot) == ["total", "", "2", "1"]


def test_mr_table_total_row_counts_depths() -> None:
    df = pd.DataFrame(
        {"M0": [[1], "", [10, 14]], "M1": ["", [2], []]},
        index=[0, 1, 2],
    )
    children = mrTableData(df)
    assert _cells(children[2].children) == ["total", "", "3", "1"]


def test_mr_table_highlights_winner_row() -> None:
    children = mrTableData(_table(), win_track=2)
    rows = _rows(children)
    winner = rows[1]
    assert _cells(winner) == [f"{ld.WIN_TRACK_ICON} 2", "", "", "[0]"]
    assert all(_props(cell).get("bg") == "violet.9" for cell in winner.children)
    assert all(_props(cell).get("fw") == 700 for cell in winner.children)
    assert all("bg" not in _props(cell) for cell in rows[0].children)
    assert all("bg" not in _props(cell) for cell in rows[2].children)


def test_mr_table_no_winner_without_history() -> None:
    children = mrTableData(_table(), win_track=None)
    assert all("bg" not in _props(cell) for row in _rows(children) for cell in row.children)
    assert all(
        ld.WIN_TRACK_ICON not in cell.children
        for row in _rows(children)
        for cell in row.children
    )


def test_history_content_tables_are_collapsible() -> None:
    children = historyContent(
        {"matrices": 1},
        pd.DataFrame({"marker": ["M0"], "excess": [1.0]}),
        go.Figure(),
        go.Figure(),
        freq_df=pd.DataFrame({"class": ["normal"], "count": [1]}),
    )
    accordion = children[-1]
    assert accordion.multiple is True
    assert accordion.value == ["markers", "Победители по признаку частотности"]
    assert [item.value for item in accordion.children] == accordion.value


def test_history_content_includes_dynamics_section() -> None:
    dynamics = pd.DataFrame(
        [{"run": 1, "order": 1, "W": 240, "cov2": 0.25}]
    )
    children = historyContent(
        {"matrices": 0},
        pd.DataFrame(),
        go.Figure(),
        go.Figure(),
        dynamics_df=dynamics,
    )
    values = [item.value for item in children[-1].children]
    assert "Динамика: multi-scale" in values
