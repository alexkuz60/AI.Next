from __future__ import annotations

from layout import dataTable, placeholder, sectionChevron, sectionHeader


def _rows(table) -> list:
    return table.children[1].children


def _cells(row) -> list:
    return [cell.children for cell in row.children]


def test_data_table_head() -> None:
    table = dataTable([{"a": 1, "b": 2}], (("a", "A"), ("b", "B")))
    head = table.children[0].children.children
    assert [cell.children for cell in head] == ["A", "B"]


def test_data_table_rows_follow_columns() -> None:
    table = dataTable(
        [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
        (("b", "B"), ("a", "A")),
    )
    assert [_cells(row) for row in _rows(table)] == [["2", "1"], ["4", "3"]]


def test_data_table_missing_key_is_empty() -> None:
    table = dataTable([{"a": 1}], (("a", "A"), ("b", "B")))
    assert _cells(_rows(table)[0]) == ["1", ""]


def test_placeholder_is_dimmed_text() -> None:
    text = placeholder("нет данных")
    assert text.children == "нет данных"


def test_section_chevron_direction() -> None:
    assert sectionChevron(True).icon == "tabler:chevron-up"
    assert sectionChevron(False).icon == "tabler:chevron-down"


def test_section_header_keeps_button_id() -> None:
    header = sectionHeader("Поле", "id-but-toggle-graph", opened=False)
    assert header.children[0].children == "Поле"
    assert header.children[1].id == "id-but-toggle-graph"
