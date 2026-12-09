"""Сегменты: границы из потока ключей, а не из потока победителей.

Сигнатура матрицы — гистограмма классов амплитуды её маркеров. Сегмент —
максимальный отрезок матриц подряд с одной сигнатурой. Победитель в расчёт не
входит, поэтому сдвиг ряда победителей границы не меняет и структура известна
в момент ``t``.
"""

from __future__ import annotations

import pandas as pd

import libcore as lc


def matrix_signature(
    occurrences: pd.DataFrame,
    classes: pd.DataFrame,
) -> pd.DataFrame:
    """Dominant amplitude class of the distinct markers of every matrix."""
    columns = ["matrix_id", "order_index", "hist_back", "signature"]
    if occurrences is None or occurrences.empty or classes is None or classes.empty:
        return pd.DataFrame(columns=columns)

    names = list(lc.AMPLITUDE_CLASSES)
    merged = occurrences.merge(classes, on="marker_id", how="left")
    rows: list[dict] = []
    for (order_index, matrix_id, hist_back), frame in merged.groupby(
        ["order_index", "matrix_id", "hist_back"], sort=False
    ):
        present = frame.drop_duplicates("marker_id")["classes"].dropna()
        letters = [letter for value in present for letter in value]
        counts = [letters.count(name) for name in names]
        dominant = names[int(max(range(len(names)), key=lambda i: counts[i]))]
        rows.append(
            {
                "matrix_id": int(matrix_id),
                "order_index": int(order_index),
                "hist_back": int(hist_back),
                "signature": dominant,
            }
        )
    return pd.DataFrame.from_records(rows, columns=columns)


def detect_segments(
    occurrences: pd.DataFrame,
    classes: pd.DataFrame,
) -> pd.DataFrame:
    """Split every order into maximal runs of one matrix signature."""
    columns = [
        "order_index",
        "segment_id",
        "start_hist_back",
        "end_hist_back",
        "matrices",
        "signature",
    ]
    signatures = matrix_signature(occurrences, classes)
    if signatures.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict] = []
    for order_index, frame in signatures.groupby("order_index", sort=True):
        frame = frame.sort_values("hist_back", ascending=False).reset_index(drop=True)
        segment_id = 0
        start = 0
        for index in range(1, len(frame) + 1):
            changed = index == len(frame) or (
                frame["signature"].iloc[index] != frame["signature"].iloc[start]
            )
            if not changed:
                continue
            chunk = frame.iloc[start:index]
            rows.append(
                {
                    "order_index": int(order_index),
                    "segment_id": segment_id,
                    "start_hist_back": int(chunk["hist_back"].iloc[0]),
                    "end_hist_back": int(chunk["hist_back"].iloc[-1]),
                    "matrices": int(len(chunk)),
                    "signature": chunk["signature"].iloc[0],
                }
            )
            segment_id += 1
            start = index
    return pd.DataFrame.from_records(rows, columns=columns)


def segment_of(segments: pd.DataFrame, order_index: int, hist_back: int) -> int | None:
    """Segment id of a matrix, or ``None`` when it is outside every segment."""
    if segments is None or segments.empty:
        return None
    frame = segments[segments["order_index"] == int(order_index)]
    for row in frame.itertuples(index=False):
        if int(row.end_hist_back) <= int(hist_back) <= int(row.start_hist_back):
            return int(row.segment_id)
    return None
